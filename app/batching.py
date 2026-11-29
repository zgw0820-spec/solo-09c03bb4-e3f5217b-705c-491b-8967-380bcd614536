"""组批推理编排。

每个专家对应一个 ExpertWorker：
- 拥有独立的有界等候队列（容量 queue_max）；
- 单消费者任务，同一时刻该专家只推理一个批次（asyncio.Lock 再兜底）；
- 可暂停/恢复：暂停期间不再启动新批次，已入队样本保留；
- 各专家互不阻塞，某个专家暂停不影响其他专家出分；
- 支持撤回样本：仍在等候队列里的立即摘除（名额立即可用），已被消费者
  领走凑批但批次尚未开跑的不再参与推理，已开跑批次照常完成。

Orchestrator 负责门控路由与受理规则：
- 每条向量交给门控权重最高的两个专家；
- 两个目标队列都有空位才受理，样本在两边同时入队；
- 任一队列满则整体拒绝（两边都不入队），返回忙；
- 两个专家都出分后按归一化权重合成最终缺陷分数；
- conclusion_only（只要结论）样本：首位专家出分后，若另一专家在 [0,1]
  内无论给分多少，按原权重与阈值得到的复检结论都唯一，则提前结单：
  缺失专家分与总分留空、结论冻结，并撤回另一专家未开跑的任务；
  结论仍有两种可能时，等齐两分后按普通流程结单。
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Dict, List, Optional, Tuple

import numpy as np

from .config import settings
from .models import ExpertPool, GateDecision

logger = logging.getLogger("qc_scheduler")

ScoreCallback = Callable[[str, int, float], Awaitable[None]]


@dataclass
class QueueItem:
    sample_id: str
    vector: np.ndarray


@dataclass
class _SampleRecord:
    sample_id: str
    vector: np.ndarray
    selected_experts: List[int]
    normalized_weights: Dict[int, float]
    raw_weights: Dict[int, float]
    conclusion_only: bool = False
    scores: Dict[int, float] = field(default_factory=dict)
    status: str = "queued"
    detail: Optional[str] = None
    final_score: Optional[float] = None
    reinspect: Optional[bool] = None
    # 提前结单标记：结论已固定，迟到的第二份分数不再改写结果
    early_closed: bool = False
    # 已被撤回的专家：其队列任务已摘除/已开跑批次完成后分数被丢弃
    revoked_experts: List[int] = field(default_factory=list)


class ExpertWorker:
    """单个专家的组批推理工作线程（协程）。"""

    def __init__(
        self,
        expert_id: int,
        pool: ExpertPool,
        executor: ThreadPoolExecutor,
        on_score: ScoreCallback,
        batch_size: int,
        queue_max: int,
        linger_seconds: float,
        inference_delay_seconds: float = 0.0,
    ) -> None:
        self.expert_id = expert_id
        self._pool = pool
        self._executor = executor
        self._on_score = on_score
        self._batch_size = batch_size
        self._inference_delay = inference_delay_seconds
        self._queue: asyncio.Queue[QueueItem] = asyncio.Queue(maxsize=queue_max)
        self._infer_lock = asyncio.Lock()
        # 运行信号：set=运行中，clear=已暂停
        self._running = asyncio.Event()
        self._running.set()
        self._task: Optional[asyncio.Task[None]] = None
        self._linger = linger_seconds
        self._running_batch = False
        self._total_batches = 0
        self._total_samples = 0
        # 已被消费者从等候队列领出、但批次尚未推理完成的条目（含暂停等待/凑批中）
        self._active_items: List[QueueItem] = []
        # 已撤回的样本号：条目可能正在凑批/已开跑，回调时按此丢弃
        self._cancelled: set[str] = set()

    @property
    def queue_max(self) -> int:
        return self._queue.maxsize

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    @property
    def paused(self) -> bool:
        return not self._running.is_set()

    @property
    def running_batch(self) -> bool:
        return self._running_batch

    def has_free_slot(self) -> bool:
        return self._queue.qsize() < self._queue.maxsize

    def try_enqueue(self, item: QueueItem) -> bool:
        try:
            self._queue.put_nowait(item)
            return True
        except asyncio.QueueFull:
            return False

    def queued_sample_ids(self) -> List[str]:
        """仍在等候队列（尚未被消费者领走）的样本号，保持队列顺序。"""
        return [it.sample_id for it in self._queue._queue]  # type: ignore[attr-defined]

    def _remove_from_waiting_queue(self, sample_id: str) -> bool:
        """从等候队列摘除指定样本；队列其余条目顺序不变，名额立即释放。"""
        deque = self._queue._queue  # type: ignore[attr-defined]
        for item in deque:
            if item.sample_id == sample_id:
                deque.remove(item)
                # 与消费者 get() 配对，维护 unfinished_tasks 计数
                self._queue.task_done()
                return True
        return False

    def revoke_sample(self, sample_id: str) -> str:
        """撤回该专家名下尚未开跑的样本任务。

        返回：
        - "removed"：样本在等候队列中，已立即摘除，等候位立即可用；
        - "staged"：样本已被消费者领走凑批/在暂停等待，批次尚未开跑，
          已标记撤回，本批次不会再带它推理；
        - "running"：所在批次已经开跑，无法撤回，批次照常完成，
          分数回调时由编排器丢弃；
        - "not_found"：该专家名下已无此样本（已出分或已撤回）。
        """
        self._cancelled.add(sample_id)
        if self._remove_from_waiting_queue(sample_id):
            logger.info(
                "expert %s revoked sample %s from waiting queue",
                self.expert_id,
                sample_id,
            )
            return "removed"
        if not self._running_batch and any(
            it.sample_id == sample_id for it in self._active_items
        ):
            logger.info(
                "expert %s revoked staged sample %s (batch not started)",
                self.expert_id,
                sample_id,
            )
            return "staged"
        if any(it.sample_id == sample_id for it in self._active_items):
            return "running"
        return "not_found"

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._running.clear()
            logger.info("expert %s paused", self.expert_id)
        else:
            self._running.set()
            logger.info("expert %s resumed", self.expert_id)

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._consume(), name=f"expert-{self.expert_id}")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def stats(self) -> Dict[str, object]:
        return {
            "expert_id": self.expert_id,
            "paused": self.paused,
            "queue_depth": self._queue.qsize(),
            "queue_max": self._queue.maxsize,
            "batch_size": self._batch_size,
            "running_batch": self._running_batch,
            "total_batches": self._total_batches,
            "total_samples": self._total_samples,
        }

    async def _consume(self) -> None:
        while True:
            # 1) 阻塞等待第一条样本
            first = await self._queue.get()
            self._active_items = [first]
            gotten = 1
            try:
                # 2) 暂停期间不启动新批次，已入队样本保留
                await self._running.wait()
                # 3) 短暂等候以凑成一批（不超过 batch_size）
                if self._linger > 0:
                    await asyncio.sleep(self._linger)
                while len(self._active_items) < self._batch_size:
                    try:
                        self._active_items.append(self._queue.get_nowait())
                        gotten += 1
                    except asyncio.QueueEmpty:
                        break

                # 4) 批次开跑前摘除已撤回样本（含凑批期间被撤回的）
                items = [
                    it for it in self._active_items if it.sample_id not in self._cancelled
                ]
                revoked_in_stage = len(self._active_items) - len(items)
                if items:
                    # 5) 同一时刻该专家只跑一批；已开跑批次不被撤回打断
                    self._running_batch = True
                    async with self._infer_lock:
                        if self._inference_delay > 0:
                            # 模拟模型推理耗时，便于在测试中观察排队与忙状态
                            await asyncio.sleep(self._inference_delay)
                        vectors = [it.vector for it in items]
                        scores = await asyncio.get_running_loop().run_in_executor(
                            self._executor, self._pool.infer, self.expert_id, vectors
                        )
                    self._total_batches += 1
                    self._total_samples += len(items)
                    # 6) 逐条回调上报分数；批次开跑后撤回的（running）在此被丢弃
                    for item, score in zip(items, scores):
                        if item.sample_id in self._cancelled:
                            logger.info(
                                "expert %s discards late score for revoked sample %s",
                                self.expert_id,
                                item.sample_id,
                            )
                            continue
                        await self._on_score(item.sample_id, self.expert_id, float(score))
                if revoked_in_stage:
                    logger.info(
                        "expert %s dropped %s revoked item(s) before batch start",
                        self.expert_id,
                        revoked_in_stage,
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("expert %s batch failed", self.expert_id)
            finally:
                self._running_batch = False
                self._active_items = []
                for _ in range(gotten):
                    self._queue.task_done()


class Orchestrator:
    """门控路由 + 双队列受理 + 分数合成。"""

    def __init__(
        self,
        batch_size: Optional[int] = None,
        queue_max: Optional[int] = None,
        linger_seconds: Optional[float] = None,
        inference_delay_seconds: Optional[float] = None,
    ) -> None:
        self._pool = ExpertPool()
        # 每个专家最多一个批次在跑，线程池容量与专家数相同
        self._executor = ThreadPoolExecutor(
            max_workers=self._pool.expert_count, thread_name_prefix="expert-infer"
        )
        self._records: Dict[str, _SampleRecord] = {}
        # 受理锁：保证“检查两个队列空位 + 双边入队”是原子操作
        self._admission_lock = asyncio.Lock()
        linger = (
            settings.batch_linger_ms / 1000.0
            if linger_seconds is None
            else linger_seconds
        )
        delay = (
            settings.inference_delay_ms / 1000.0
            if inference_delay_seconds is None
            else inference_delay_seconds
        )
        self._workers: List[ExpertWorker] = [
            ExpertWorker(
                expert_id=i,
                pool=self._pool,
                executor=self._executor,
                on_score=self._on_score,
                batch_size=settings.batch_size if batch_size is None else batch_size,
                queue_max=settings.queue_max if queue_max is None else queue_max,
                linger_seconds=linger,
                inference_delay_seconds=delay,
            )
            for i in range(self._pool.expert_count)
        ]

    @property
    def pool(self) -> ExpertPool:
        return self._pool

    @property
    def workers(self) -> List[ExpertWorker]:
        return list(self._workers)

    def worker(self, expert_id: int) -> ExpertWorker:
        return self._workers[expert_id]

    async def start(self) -> None:
        for worker in self._workers:
            worker.start()
        logger.info(
            "orchestrator started: %s experts, batch_size=%s, queue_max=%s",
            len(self._workers),
            settings.batch_size,
            settings.queue_max,
        )

    async def stop(self) -> None:
        for worker in self._workers:
            await worker.stop()
        self._executor.shutdown(wait=False, cancel_futures=True)

    async def submit(
        self, vector: np.ndarray, conclusion_only: bool = False
    ) -> Tuple[bool, dict]:
        """提交一条向量。

        返回 (是否受理, 内容字典)。拒绝时两边队列都不会入队。
        conclusion_only=True 表示只要复检结论：首位专家出分后若结论已唯一，
        允许提前结单并撤回另一专家未开跑的任务；受理与排队规则不变。
        """
        decision: GateDecision = self._pool.route(vector)
        selected = list(decision.selected_experts)
        targets = [self._workers[i] for i in selected]

        async with self._admission_lock:
            busy = [w.expert_id for w in targets if not w.has_free_slot()]
            if busy:
                return False, {
                    "detail": "目标专家队列已满，样本被拒收（两边均未入队）",
                    "busy_experts": busy,
                    "selected_experts": selected,
                }

            sample_id = uuid.uuid4().hex
            record = _SampleRecord(
                sample_id=sample_id,
                vector=vector,
                selected_experts=selected,
                normalized_weights={
                    selected[0]: decision.normalized_weights[0],
                    selected[1]: decision.normalized_weights[1],
                },
                raw_weights={
                    selected[0]: decision.raw_weights[0],
                    selected[1]: decision.raw_weights[1],
                },
                conclusion_only=conclusion_only,
            )
            self._records[sample_id] = record

            # 锁内已确认两边都有空位，put_nowait 不会失败
            for worker in targets:
                ok = worker.try_enqueue(QueueItem(sample_id, vector))
                assert ok, "admission lock 保证入队不会失败"

            queue_positions = {
                str(w.expert_id): w.queue_depth for w in targets
            }
            return True, {
                "sample_id": sample_id,
                "status": record.status,
                "conclusion_only": conclusion_only,
                "selected_experts": [
                    {
                        "expert_id": expert_id,
                        "raw_weight": record.raw_weights[expert_id],
                        "normalized_weight": record.normalized_weights[expert_id],
                    }
                    for expert_id in selected
                ],
                "queue_positions": queue_positions,
            }

    async def _on_score(self, sample_id: str, expert_id: int, score: float) -> None:
        record = self._records.get(sample_id)
        if record is None:  # 理论上不会发生
            return
        # 已结单（含提前结单）后才到达的迟到分数：结果固定，一律丢弃
        if record.status == "completed":
            logger.info(
                "sample %s already finalized, late score from expert %s ignored",
                sample_id,
                expert_id,
            )
            return
        record.scores[expert_id] = score
        if record.status == "queued":
            record.status = "processing"

        # 只要结论的样本：首位专家出分后，先看结论是否已唯一
        if record.conclusion_only and len(record.scores) == 1:
            verdict = self._early_verdict(record)
            if verdict is not None:
                self._finalize_early(record, verdict, score, expert_id)
                return

        # 结论仍有两种可能，或为普通请求：等齐两位专家的分数
        if len(record.scores) == len(record.selected_experts):
            self._finalize_full(record)

    @staticmethod
    def _early_verdict(record: _SampleRecord) -> Optional[bool]:
        """首份分数到达后，另一专家在 [0,1] 内任意给分，复检结论是否唯一。

        合成总分 final = w_a * s_a + w_m * s_m，其中缺失专家权重 w_m > 0、
        其分数 s_m ∈ [0,1]（含两端）。阈值判定沿用普通请求的原始权重与阈值。
        结论唯一（恒复检或恒不复检）时返回该结论，否则返回 None 表示需等齐。
        """
        scored = next(iter(record.scores))
        missing = next(e for e in record.selected_experts if e != scored)
        known = record.scores[scored]
        w_known = record.normalized_weights[scored]
        w_missing = record.normalized_weights[missing]
        base = w_known * known
        lowest = base                      # s_missing = 0
        highest = base + w_missing         # s_missing = 1
        threshold = settings.reinspect_threshold
        always_reinspect = lowest >= threshold
        never_reinspect = highest < threshold
        if always_reinspect:
            return True
        if never_reinspect:
            return False
        return None

    def _finalize_early(
        self,
        record: _SampleRecord,
        verdict: bool,
        first_score: float,
        scored_expert: int,
    ) -> None:
        missing = next(e for e in record.selected_experts if e != scored_expert)
        record.reinspect = verdict
        # 缺的专家分与总分留空（None），查询结果就此固定
        record.final_score = None
        record.early_closed = True
        record.status = "completed"
        record.detail = (
            "提前结单：仅凭专家 %s 的分数 %.6f 即可确定复检结论，"
            "专家 %s 的任务已撤回，其分数与总分留空"
            % (scored_expert, first_score, missing)
        )
        outcome = self._workers[missing].revoke_sample(record.sample_id)
        record.revoked_experts = [missing]
        logger.info(
            "sample %s early-closed reinspect=%s (expert %s scored %.4f), "
            "revoke expert %s -> %s",
            record.sample_id,
            verdict,
            scored_expert,
            first_score,
            missing,
            outcome,
        )

    def _finalize_full(self, record: _SampleRecord) -> None:
        final_score = sum(
            record.normalized_weights[e] * record.scores[e]
            for e in record.selected_experts
        )
        record.final_score = float(final_score)
        record.reinspect = final_score >= settings.reinspect_threshold
        record.status = "completed"
        logger.info(
            "sample %s completed final_score=%.4f reinspect=%s",
            record.sample_id,
            final_score,
            record.reinspect,
        )

    def get_status(self, sample_id: str) -> Optional[dict]:
        record = self._records.get(sample_id)
        if record is None:
            return None
        return {
            "sample_id": record.sample_id,
            "status": record.status,
            "conclusion_only": record.conclusion_only,
            "early_closed": record.early_closed,
            "selected_experts": list(record.selected_experts),
            "expert_scores": [
                {
                    "expert_id": expert_id,
                    "score": record.scores.get(expert_id),
                    "normalized_weight": record.normalized_weights[expert_id],
                    "done": expert_id in record.scores,
                }
                for expert_id in record.selected_experts
            ],
            "final_score": record.final_score,
            "reinspect": record.reinspect,
            "detail": record.detail,
        }

    def set_paused(self, expert_id: int, paused: bool) -> None:
        self._workers[expert_id].set_paused(paused)

    def expert_statuses(self) -> List[dict]:
        return [w.stats() for w in self._workers]
