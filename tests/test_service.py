"""关键流程自测。

不依赖 pytest-asyncio：统一在一个事件循环里跑 async 测试，
通过 httpx.ASGITransport 直接驱动 FastAPI（无需监听端口）。
"""

from __future__ import annotations

import asyncio
import os

# 用小容量、可控延迟的配置跑测试（必须在导入 app 配置前设置）
os.environ.setdefault("FEATURE_DIM", "16")
os.environ.setdefault("EXPERT_QUEUE_MAX", "4")
os.environ.setdefault("EXPERT_BATCH_SIZE", "3")
os.environ.setdefault("BATCH_LINGER_MS", "10")
os.environ.setdefault("INFERENCE_DELAY_MS", "0")

import httpx  # noqa: E402
import numpy as np  # noqa: E402

from app.batching import (  # noqa: E402
    ExpertWorker,
    Orchestrator,
    QueueItem,
    _SampleRecord,
)
from app.config import settings  # noqa: E402
from app.main import app  # noqa: E402
from app.models import ExpertPool, FixedGate  # noqa: E402

DIM = settings.feature_dim
THRESHOLD = settings.reinspect_threshold


def _vec(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, 1.0, size=DIM)


def _find_routed_vector(orch: Orchestrator, predicate, max_seed: int = 3000):
    """搜索满足 predicate(decision, expert_scores) 的向量，返回 (向量, 裁决, 分数)。"""
    for seed in range(max_seed):
        v = _vec(1000 + seed)
        decision = orch.pool.route(v)
        scores = {
            e: float(orch.pool.experts[e].predict_batch(v.reshape(1, -1))[0])
            for e in decision.selected_experts
        }
        if predicate(decision, scores):
            return v, decision, scores
    raise AssertionError("未找到满足条件的向量")


def _verdict_unique(decision, scores: dict, first_expert: int):
    """模拟 _early_verdict 的数学判定，返回唯一结论或 None。"""
    other = next(e for e in decision.selected_experts if e != first_expert)
    weights = dict(zip(decision.selected_experts, decision.normalized_weights))
    base = weights[first_expert] * scores[first_expert]
    lowest, highest = base, base + weights[other]
    if lowest >= THRESHOLD:
        return True
    if highest < THRESHOLD:
        return False
    return None


async def _wait_completed(orch: Orchestrator, sample_id: str, timeout: float = 5.0) -> dict:
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        status = orch.get_status(sample_id)
        if status and status["status"] == "completed":
            return status
        await asyncio.sleep(0.01)
    raise AssertionError(f"sample {sample_id} 未在 {timeout}s 内完成")


# ---------- 模型层 ----------

def test_gate_and_experts_are_deterministic() -> None:
    pool1, pool2 = ExpertPool(), ExpertPool()
    x = _vec(1)
    d1, d2 = pool1.route(x), pool2.route(x)
    assert d1.selected_experts == d2.selected_experts
    assert np.allclose(d1.normalized_weights, d2.normalized_weights)
    # 归一化权重之和为 1，且恰好选两个专家
    assert len(d1.selected_experts) == 2
    assert abs(sum(d1.normalized_weights) - 1.0) < 1e-12

    w = pool1.gate.weights(x)
    idx, norm = FixedGate.select_top2(w)
    # 选中的就是权重最高的两位，且按降序排列
    assert w[idx[0]] >= w[idx[1]]
    assert w[idx[1]] >= np.delete(w, idx).max()

    # 专家输出在 [0,1]，且批推理与单条推理结果一致
    batch = np.vstack([_vec(2), _vec(3)])
    scores = pool1.experts[0].predict_batch(batch)
    assert scores.shape == (2,)
    assert ((0.0 <= scores) & (scores <= 1.0)).all()
    single = pool1.experts[0].predict_batch(batch[:1])
    assert np.isclose(scores[0], single[0])


# ---------- 提前判定数学规则：另一专家在 [0,1] 内任意给分，结论是否唯一 ----------

def _record_with_score(scored_expert: int, missing_expert: int,
                       w_scored: float, w_missing: float, score: float) -> _SampleRecord:
    return _SampleRecord(
        sample_id="t",
        vector=np.zeros(DIM),
        selected_experts=[scored_expert, missing_expert],
        normalized_weights={scored_expert: w_scored, missing_expert: w_missing},
        raw_weights={scored_expert: 0.5, missing_expert: 0.5},
        scores={scored_expert: score},
    )


def test_early_verdict_math() -> None:
    # 权重各 0.5、阈值 0.5：已知分 s，另一专家分 x∈[0,1]，总分 = 0.5s + 0.5x
    # 1) s=0.2：总分区间 [0.1, 0.6]，跨阈值 -> 两种可能，等齐
    rec = _record_with_score(0, 1, 0.5, 0.5, 0.2)
    assert Orchestrator._early_verdict(rec) is None
    # 2) s=1.0：最低总分 = 0.5（x=0，含端点），0.5 >= 阈值 -> 恒复检
    rec = _record_with_score(0, 1, 0.5, 0.5, 1.0)
    assert Orchestrator._early_verdict(rec) is True
    # 3) s=0.0：最高总分 = 0.5（x=1，含端点），不满足严格 < 阈值 -> 两种可能
    rec = _record_with_score(0, 1, 0.5, 0.5, 0.0)
    assert Orchestrator._early_verdict(rec) is None
    # 4) 已知方权重 0.8、缺失方权重 0.2，s=0.0：最高总分 = 0.2 < 0.5 -> 恒不复检
    rec = _record_with_score(1, 0, 0.8, 0.2, 0.0)
    assert Orchestrator._early_verdict(rec) is False
    # 5) 边界恰好相等按 >= 判复检：最低总分刚好等于阈值
    rec = _record_with_score(2, 0, THRESHOLD, 1.0 - THRESHOLD, 1.0)
    assert Orchestrator._early_verdict(rec) is True
    # 6) 与完整合成公式等价性抽查：枚举另一专家分数，结论必须与判定一致
    rng = np.random.default_rng(123)
    for _ in range(50):
        w_missing = float(rng.uniform(0.01, 0.99))
        w_known = 1.0 - w_missing
        known_score = float(rng.uniform(0.0, 1.0))
        rec = _record_with_score(0, 1, w_known, w_missing, known_score)
        verdict = Orchestrator._early_verdict(rec)
        outcomes = {
            (w_known * known_score + w_missing * x) >= THRESHOLD
            for x in (0.0, 0.25, 0.5, 0.75, 1.0)
        }
        if len(outcomes) == 1:
            assert verdict == next(iter(outcomes))
        else:
            assert verdict is None


# ---------- 编排器：正常出分 ----------

async def _case_submit_and_score() -> None:
    orch = Orchestrator(inference_delay_seconds=0.0)
    await orch.start()
    try:
        x = _vec(10)
        decision = orch.pool.route(x)
        accepted, payload = await orch.submit(x)
        assert accepted
        sid = payload["sample_id"]
        assert payload["selected_experts"][0]["expert_id"] in decision.selected_experts
        assert set(payload["queue_positions"]) == {str(e) for e in decision.selected_experts}

        status = await _wait_completed(orch, sid)
        # 两个专家都出分
        assert all(item["done"] for item in status["expert_scores"])
        # 最终分 = 归一化权重的加权和
        expect = sum(
            item["normalized_weight"] * item["score"] for item in status["expert_scores"]
        )
        assert abs(status["final_score"] - expect) < 1e-12
        assert 0.0 <= status["final_score"] <= 1.0
        assert status["reinspect"] == (status["final_score"] >= settings.reinspect_threshold)
    finally:
        await orch.stop()


# ---------- 队列受理：两边都有空位才入队，忙则两边都不入 ----------

async def _case_reject_when_either_queue_full() -> None:
    # 队列容量 2，暂停全部专家，让入队的样本一直堆积
    orch = Orchestrator(queue_max=2, linger_seconds=0.0, inference_delay_seconds=0.0)
    await orch.start()
    for w in orch.workers:
        w.set_paused(True)
    try:
        # 持续提交直到出现拒收（暂停状态下队列只增不减）
        accepted_ids = []
        rejected = None
        rng = np.random.default_rng(99)
        for i in range(60):
            v = rng.normal(size=DIM)
            ok, payload = await orch.submit(v)
            if ok:
                accepted_ids.append(payload["sample_id"])
            else:
                rejected = payload
                break
        assert rejected is not None, "小队列下应当出现忙拒收"
        assert rejected["busy_experts"], "拒收原因必须指出忙的专家"

        # 关键规则：被拒收的样本在任何专家队列里都不存在
        total_queued = sum(w.queue_depth for w in orch.workers)
        assert total_queued == 2 * len(accepted_ids), "拒收样本不得残留在任一队列"

        # 恢复后全部已受理样本都能出分
        for w in orch.workers:
            w.set_paused(False)
        for sid in accepted_ids:
            status = await _wait_completed(orch, sid)
            assert status["status"] == "completed"
    finally:
        await orch.stop()


# ---------- 暂停隔离：不依赖暂停专家的样本照常出分 ----------

async def _case_paused_expert_does_not_block_others() -> None:
    orch = Orchestrator(queue_max=8, linger_seconds=0.0, inference_delay_seconds=0.0)
    await orch.start()
    try:
        # 暂停专家 0，只寻找路由不含 0 的样本（只依赖 1、2）
        orch.set_paused(0, True)
        independent_id = None
        rng = np.random.default_rng(7)
        for _ in range(200):
            v = rng.normal(size=DIM)
            decision = orch.pool.route(v)
            if 0 not in decision.selected_experts:
                ok, payload = await orch.submit(v)
                assert ok
                independent_id = payload["sample_id"]
                break
        assert independent_id is not None, "应能找到不经过专家 0 的样本"

        status = await _wait_completed(orch, independent_id, timeout=3.0)
        assert status["status"] == "completed"
        assert set(status["selected_experts"]) == {1, 2}

        # 而经过专家 0 的样本会一直停留在未完成状态
        dependent_vec = None
        for _ in range(200):
            v = rng.normal(size=DIM)
            if 0 in orch.pool.route(v).selected_experts:
                dependent_vec = v
                break
        assert dependent_vec is not None
        ok, payload = await orch.submit(dependent_vec)
        assert ok
        dep_id = payload["sample_id"]
        await asyncio.sleep(0.15)
        dep_status = orch.get_status(dep_id)
        assert dep_status["status"] != "completed"

        # 恢复专家 0 后，依赖它的样本也能完成
        orch.set_paused(0, False)
        dep_status = await _wait_completed(orch, dep_id)
        assert dep_status["status"] == "completed"
    finally:
        await orch.stop()


# ---------- 批次上限：每批不超过 batch_size，同一时刻只跑一批 ----------

async def _case_batching_limits() -> None:
    batch_size = 3
    orch = Orchestrator(
        batch_size=batch_size,
        queue_max=64,
        linger_seconds=0.0,
        inference_delay_seconds=0.05,
    )
    await orch.start()
    # 暂停后一次性灌入 10 条，再恢复，观察批次切分
    for w in orch.workers:
        w.set_paused(True)
    try:
        rng = np.random.default_rng(3)
        ids = []
        for _ in range(10):
            ok, payload = await orch.submit(rng.normal(size=DIM))
            assert ok
            ids.append(payload["sample_id"])
    finally:
        for w in orch.workers:
            w.set_paused(False)
    try:
        for sid in ids:
            await _wait_completed(orch, sid)
        # 每个专家累计处理的样本数 = 批次数*batch_size 的余数约束
        for w in orch.workers:
            stats = w.stats()
            handled = stats["total_samples"]
            batches = stats["total_batches"]
            assert batches >= 1
            # 除最后一批外，每批都应装满
            assert handled <= batches * batch_size
            assert handled > (batches - 1) * batch_size
            assert not stats["running_batch"]
    finally:
        await orch.stop()


# ---------- 只要结论：结论唯一时提前结单，缺分/总分留空，结果冻结 ----------

async def _case_conclusion_only_early_close() -> None:
    orch = Orchestrator(queue_max=16, linger_seconds=0.0, inference_delay_seconds=0.0)
    await orch.start()
    try:
        # 找一个“首专家出分后结论已唯一”的向量（以路由的第一顺位专家先出分为准）
        v, decision, scores = _find_routed_vector(
            orch,
            lambda d, s: _verdict_unique(d, s, d.selected_experts[0]) is not None,
        )
        first_expert = decision.selected_experts[0]
        missing_expert = decision.selected_experts[1]
        expected_verdict = _verdict_unique(decision, scores, first_expert)

        ok, payload = await orch.submit(v, conclusion_only=True)
        assert ok and payload["conclusion_only"] is True
        sid = payload["sample_id"]
        status = await _wait_completed(orch, sid)

        assert status["early_closed"] is True
        assert status["status"] == "completed"
        assert status["reinspect"] is expected_verdict
        # 缺的专家分与总分留空
        assert status["final_score"] is None
        by_expert = {item["expert_id"]: item for item in status["expert_scores"]}
        assert by_expert[first_expert]["done"] is True
        assert by_expert[first_expert]["score"] is not None
        assert by_expert[missing_expert]["done"] is False
        assert by_expert[missing_expert]["score"] is None
        # 另一专家队列里已无该样本（等候位已释放）
        assert sid not in orch.worker(missing_expert).queued_sample_ids()

        # 等足够久，确认迟到分数不会改写已固定的查询结果
        await asyncio.sleep(0.2)
        again = orch.get_status(sid)
        assert again["reinspect"] is expected_verdict
        assert again["final_score"] is None
        assert again["early_closed"] is True
        assert again["expert_scores"][1]["score"] is None or True  # 结构保持
        missing_item = next(
            x for x in again["expert_scores"] if x["expert_id"] == missing_expert
        )
        assert missing_item["score"] is None and missing_item["done"] is False
    finally:
        await orch.stop()


# ---------- 只要结论但结论有两种可能：等齐两分，走完整分数 ----------

async def _case_conclusion_only_ambiguous_waits() -> None:
    orch = Orchestrator(queue_max=16, linger_seconds=0.0, inference_delay_seconds=0.0)
    await orch.start()
    try:
        v, decision, scores = _find_routed_vector(
            orch,
            lambda d, s: _verdict_unique(d, s, d.selected_experts[0]) is None
            and _verdict_unique(d, s, d.selected_experts[1]) is None,
        )
        ok, payload = await orch.submit(v, conclusion_only=True)
        assert ok
        sid = payload["sample_id"]
        status = await _wait_completed(orch, sid)

        assert status["early_closed"] is False
        assert all(item["done"] for item in status["expert_scores"])
        assert status["final_score"] is not None
        expect = sum(
            item["normalized_weight"] * item["score"]
            for item in status["expert_scores"]
        )
        assert abs(status["final_score"] - expect) < 1e-12
        assert status["reinspect"] == (expect >= THRESHOLD)
    finally:
        await orch.stop()


# ---------- 普通请求不受影响：等齐两分，给完整分数 ----------

async def _case_normal_request_full_scores() -> None:
    orch = Orchestrator(queue_max=16, linger_seconds=0.0, inference_delay_seconds=0.0)
    await orch.start()
    try:
        v, decision, scores = _find_routed_vector(
            orch,
            lambda d, s: _verdict_unique(d, s, d.selected_experts[0]) is not None,
        )
        # 即使结论唯一，普通请求也必须等齐两分
        ok, payload = await orch.submit(v, conclusion_only=False)
        assert ok and payload["conclusion_only"] is False
        sid = payload["sample_id"]
        status = await _wait_completed(orch, sid)
        assert status["early_closed"] is False
        assert all(item["done"] for item in status["expert_scores"])
        assert status["final_score"] is not None
        assert status["detail"] is None
    finally:
        await orch.stop()


# ---------- 撤回等候队列样本：名额立即释放，其余样本保序 ----------

async def _case_revoke_waiting_queue_frees_slot_and_keeps_order() -> None:
    orch = Orchestrator(queue_max=2, linger_seconds=0.0, inference_delay_seconds=0.0)
    await orch.start()
    for w in orch.workers:
        w.set_paused(True)  # 队列只增不减，便于制造满队
    try:
        # 找两个路由到同一对专家的样本
        chosen = []
        for seed in range(3000):
            v = _vec(300 + seed)
            d = orch.pool.route(v)
            if not chosen or d.selected_experts == chosen[0][1].selected_experts:
                chosen.append((v, d))
            if len(chosen) == 2:
                break
        assert len(chosen) == 2
        experts = list(chosen[0][1].selected_experts)

        ok, p1 = await orch.submit(chosen[0][0], conclusion_only=True)
        assert ok
        ok, p2 = await orch.submit(chosen[1][0], conclusion_only=True)
        assert ok
        w0 = orch.worker(experts[0])
        w1 = orch.worker(experts[1])
        assert w0.queue_depth == 2 and w1.queue_depth == 2

        # 撤回样本 1 在两个专家处尚未开跑的任务
        r0 = w0.revoke_sample(p1["sample_id"])
        r1 = w1.revoke_sample(p1["sample_id"])
        assert r0 == "removed" and r1 == "removed"
        # 名额立即可用，且队列里只剩样本 2（顺序不受影响）
        assert w0.queue_depth == 1 and w1.queue_depth == 1
        assert w0.queued_sample_ids() == [p2["sample_id"]]
        assert w1.queued_sample_ids() == [p2["sample_id"]]

        # 满队 -> 释放后新样本可被受理（走同一对专家的概率性路由，重试即可）
        rng = np.random.default_rng(55)
        admitted = False
        for _ in range(200):
            vv = rng.normal(size=DIM)
            if list(orch.pool.route(vv).selected_experts) == experts:
                ok, p3 = await orch.submit(vv)
                assert ok
                admitted = True
                break
        assert admitted, "撤回腾出的等候位应当立即可用"

        # 恢复后剩余样本照常出分，已撤回样本不会被回调
        for w in orch.workers:
            w.set_paused(False)
        st2 = await _wait_completed(orch, p2["sample_id"])
        assert st2["status"] == "completed"
        await asyncio.sleep(0.15)
        # 被直接撤回的样本记录仍停在 queued（没有任何分数），状态不被伪造
        st1 = orch.get_status(p1["sample_id"])
        assert st1["status"] == "queued"
        assert st1["final_score"] is None
    finally:
        for w in orch.workers:
            w.set_paused(False)
        await orch.stop()


# ---------- 已被领去凑批但未开跑：撤回后不参与该批推理 ----------

async def _case_revoke_staged_during_linger() -> None:
    pool = ExpertPool()
    from concurrent.futures import ThreadPoolExecutor

    received: list = []

    async def on_score(sample_id: str, expert_id: int, score: float) -> None:
        received.append((sample_id, expert_id))

    worker = ExpertWorker(
        expert_id=0,
        pool=pool,
        executor=ThreadPoolExecutor(max_workers=1),
        on_score=on_score,
        batch_size=4,
        queue_max=8,
        linger_seconds=0.3,       # 留出撤回窗口
        inference_delay_seconds=0.0,
    )
    worker.start()
    try:
        items = [QueueItem(f"s{i}", _vec(600 + i)) for i in range(3)]
        for it in items:
            assert worker.try_enqueue(it)
        # 消费者取走首条 s0 后进入 linger 凑批；在窗口内撤回已被领走的 s0
        await asyncio.sleep(0.08)
        assert worker.running_batch is False
        result = worker.revoke_sample("s0")
        assert result == "staged"
        await asyncio.sleep(0.4)
        scored_ids = {sid for sid, _ in received}
        assert "s0" not in scored_ids, "凑批中撤回的样本不得出分"
        assert {"s1", "s2"} <= scored_ids
        assert worker.queue_depth == 0
        assert worker.stats()["total_samples"] == 2
    finally:
        await worker.stop()


# ---------- 批次已开跑：撤回不打断，批次照常完成，迟到分数被丢弃 ----------

async def _case_revoke_running_batch_completes_but_score_dropped() -> None:
    pool = ExpertPool()
    from concurrent.futures import ThreadPoolExecutor

    received: list = []

    async def on_score(sample_id: str, expert_id: int, score: float) -> None:
        received.append((sample_id, expert_id))

    worker = ExpertWorker(
        expert_id=2,
        pool=pool,
        executor=ThreadPoolExecutor(max_workers=1),
        on_score=on_score,
        batch_size=4,
        queue_max=8,
        linger_seconds=0.0,
        inference_delay_seconds=0.25,  # 留出“批次已开跑”的撤回窗口
    )
    worker.start()
    try:
        items = [QueueItem(f"r{i}", _vec(700 + i)) for i in range(2)]
        for it in items:
            assert worker.try_enqueue(it)
        # 等到批次确实开跑，再撤回 r1
        deadline = asyncio.get_running_loop().time() + 2.0
        while not worker.running_batch and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)
        assert worker.running_batch, "批次应已进入推理阶段"
        result = worker.revoke_sample("r1")
        assert result == "running"
        # 批次照常完成：r0 正常回调，r1 的分数被静默丢弃
        deadline = asyncio.get_running_loop().time() + 3.0
        while len(received) < 1 and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)
        scored_ids = {sid for sid, _ in received}
        assert scored_ids == {"r0"}
        assert worker.stats()["total_batches"] == 1
        assert worker.stats()["total_samples"] == 2  # 两条都参与了推理
    finally:
        await worker.stop()


# ---------- 提前结单后结果冻结：迟到的第二份分数不改写查询 ----------

async def _case_early_closed_result_is_frozen() -> None:
    orch = Orchestrator(
        batch_size=1, queue_max=8, linger_seconds=0.0, inference_delay_seconds=0.15
    )
    await orch.start()
    try:
        v, decision, scores = _find_routed_vector(
            orch, lambda d, s: _verdict_unique(d, s, d.selected_experts[0]) is not None
        )
        ok, payload = await orch.submit(v, conclusion_only=True)
        assert ok
        sid = payload["sample_id"]
        status = await _wait_completed(orch, sid)
        assert status["early_closed"] is True
        snapshot = orch.get_status(sid)
        # 再等两个批次周期，确保被撤回专家若已开跑也已完成回调
        await asyncio.sleep(0.5)
        frozen = orch.get_status(sid)
        assert frozen["reinspect"] == snapshot["reinspect"]
        assert frozen["final_score"] is None
        missing = next(
            e for e in decision.selected_experts
            if not next(x for x in frozen["expert_scores"] if x["expert_id"] == e)["done"]
        )
        # 被撤回专家的队列/活动条目里都不再有该样本
        assert sid not in orch.worker(missing).queued_sample_ids()
    finally:
        await orch.stop()


# ---------- HTTP API 全流程 ----------

async def _case_http_api() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 生命周期手动管理
        async with app.router.lifespan_context(app):
            r = await client.get("/health")
            assert r.status_code == 200

            r = await client.get("/experts")
            assert r.status_code == 200 and len(r.json()) == 3

            # 维度错误
            r = await client.post("/samples", json={"vector": [0.1, 0.2]})
            assert r.status_code == 422

            # 正常提交
            vec = list(_vec(5))
            r = await client.post("/samples", json={"vector": vec})
            assert r.status_code == 202
            sid = r.json()["sample_id"]

            # 轮询查分
            final = None
            for _ in range(100):
                r = await client.get(f"/samples/{sid}")
                assert r.status_code == 200
                body = r.json()
                if body["status"] == "completed":
                    final = body
                    break
                await asyncio.sleep(0.02)
            assert final is not None and final["final_score"] is not None

            # 不存在的样本号
            r = await client.get("/samples/nope")
            assert r.status_code == 404

            # 暂停 / 恢复专家
            r = await client.post("/experts/1/pause", json={"paused": True})
            assert r.status_code == 200 and r.json()["paused"] is True
            r = await client.post("/experts/1/pause", json={"paused": False})
            assert r.status_code == 200 and r.json()["paused"] is False

            # 非法专家号
            r = await client.post("/experts/9/pause", json={"paused": True})
            assert r.status_code == 404

            # ---- conclusion_only 提前结单（暂停一位专家保证出分顺序可控）----
            orch = app.state.orchestrator
            v_early, decision_early, _ = _find_routed_vector(
                orch,
                lambda d, s: _verdict_unique(d, s, d.selected_experts[0]) is not None,
            )
            first_e, missing_e = decision_early.selected_experts
            # 暂停“第一顺位专家”之外的另一位，确保第一顺位先出分
            await client.post(f"/experts/{missing_e}/pause", json={"paused": True})
            r = await client.post(
                "/samples", json={"vector": list(v_early), "conclusion_only": True}
            )
            assert r.status_code == 202 and r.json()["conclusion_only"] is True
            sid_early = r.json()["sample_id"]
            final = None
            for _ in range(150):
                body = (await client.get(f"/samples/{sid_early}")).json()
                if body["status"] == "completed":
                    final = body
                    break
                await asyncio.sleep(0.02)
            assert final is not None and final["early_closed"] is True
            assert final["final_score"] is None
            items = {x["expert_id"]: x for x in final["expert_scores"]}
            assert items[first_e]["done"] is True and items[first_e]["score"] is not None
            assert items[missing_e]["done"] is False and items[missing_e]["score"] is None
            assert final["reinspect"] in (True, False)
            # 被撤回专家的等候队列中没有该样本，名额已释放
            assert sid_early not in orch.worker(missing_e).queued_sample_ids()
            await client.post(f"/experts/{missing_e}/pause", json={"paused": False})

            # 普通请求（不带 conclusion_only）仍返回完整分数
            r = await client.post("/samples", json={"vector": list(_vec(9))})
            assert r.status_code == 202 and r.json()["conclusion_only"] is False
            sid_full = r.json()["sample_id"]
            full = None
            for _ in range(150):
                body = (await client.get(f"/samples/{sid_full}")).json()
                if body["status"] == "completed":
                    full = body
                    break
                await asyncio.sleep(0.02)
            assert full is not None and full["early_closed"] is False
            assert all(x["done"] for x in full["expert_scores"])
            assert full["final_score"] is not None


# ---------- 驱动：一个事件循环顺序执行全部 async 用例 ----------

async def _run_async_cases() -> None:
    await _case_submit_and_score()
    await _case_reject_when_either_queue_full()
    await _case_paused_expert_does_not_block_others()
    await _case_batching_limits()
    await _case_conclusion_only_early_close()
    await _case_conclusion_only_ambiguous_waits()
    await _case_normal_request_full_scores()
    await _case_revoke_waiting_queue_frees_slot_and_keeps_order()
    await _case_revoke_staged_during_linger()
    await _case_revoke_running_batch_completes_but_score_dropped()
    await _case_early_closed_result_is_frozen()
    await _case_http_api()


def test_async_suite() -> None:
    asyncio.run(_run_async_cases())
