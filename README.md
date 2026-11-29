# 质检线缺陷评分服务

质检线按缺陷分数挑出复检件。本服务用 FastAPI 接收工件特征向量，以 NumPy 运行
**固定门控**和**三个缺陷分类专家模型**：

1. 门控（softmax 线性层，权重启动时固定）为每条向量产出 3 个专家权重，
   挑选权重最高的两个专家，并按这两项权重之和重新归一化；
2. 向量被同时送入这两个专家，各专家是独立的小型 MLP（tanh 隐层 + sigmoid 输出），
   输出 0~1 的缺陷分数；
3. 两个专家都出分后，按归一化权重加权合成最终缺陷分数，
   达到 `REINSPECT_THRESHOLD`（默认 0.5）即标记 `reinspect=true`（建议复检）。

## 分拣闸模式：只取结论（conclusion_only）

产线分拣闸只关心工件要不要复检。提交时可带 `"conclusion_only": true`：

- **受理规则不变**：仍然按门控选两位专家，两边队列都有空位才受理、同时入队，
  任一队列满仍整体 503 拒收；
- **提前判定**：第一位专家出分时，设已知分 `sₐ`、归一化权重 `wₐ`，缺失专家权重
  `wₘ`（其分数 `sₘ ∈ [0,1]`，含两端），则总分取值区间为
  `[wₐ·sₐ, wₐ·sₐ + wₘ]`。若区间下界 `>= 阈值`（恒复检）或上界 `< 阈值`
  （恒不复检），则无论另一专家给多少分结论都一样，**立即提前结单**；
  若区间跨过阈值，结论仍有两种可能，则**等齐两份分数**后按普通流程判定；
- **提前结单的结果形态**：状态直接为 `completed`，`early_closed=true`，
  缺失专家的 `score` 为 `null`、`done=false`，`final_score` 也为 `null`，
  `reinspect` 已固定，`detail` 说明撤回情况。查询结果就此冻结，
  迟到的第二份分数不会改写任何字段；
- **任务撤回**：提前结单时撤回另一专家尚未开跑的任务——
  仍在等候队列里的立即摘除（等候位立即可用，其余工件保序处理），
  已被消费者领去凑批但批次未开跑的不再参与该批推理；
  **已经开跑的批次不打断、照常完成**，其迟到分数回调被静默丢弃。
  队列里其余工件仍按原顺序处理；
- 普通请求（`conclusion_only` 缺省或 `false`）行为完全不变：等齐两分、
  返回完整专家分与加权总分。

## 组批与排队规则

- 每个专家有**独立的等候队列**（容量 `EXPERT_QUEUE_MAX`，默认 32）和独立的消费者协程；
- 每个专家**同一时刻只推理一个批次**，每批不超过 `EXPERT_BATCH_SIZE`（默认 8）条，
  组批时最多额外等待 `BATCH_LINGER_MS`（默认 20ms）凑批；
- NumPy 推理在线程池中执行，不阻塞事件循环；
- **两个目标队列都有空位才受理**，样本在两边同时入队；任一队列满则整体拒绝
  （HTTP 503，`busy_experts` 指出忙的专家），**两边都不入队**；
- 专家可暂停/恢复：暂停期间不启动新批次、已入队样本保留；
  **不依赖该专家的样本照常出分**，恢复后积压样本继续处理；
- 样本状态：`queued`（已入队）→ `processing`（已有专家出分）→ `completed`
  （两分齐全，或 conclusion_only 提前结单）。

## 目录结构

```
app/
  config.py     # 环境变量配置
  models.py     # 固定门控 + 三个 NumPy 缺陷分类专家
  batching.py   # 专家组批工作线程、双队列受理、分数合成、提前结单与撤回编排
  schemas.py    # API 模型
  main.py       # FastAPI 路由与生命周期
tests/
  test_service.py            # pytest 关键流程自测（含提前结单/撤回各分支）
  smoke_http.py              # 对真实 uvicorn 进程的端到端冒烟（暂停隔离）
  smoke_conclusion_only.py   # 对真实 uvicorn 进程的端到端冒烟（提前结单 + 名额释放）
Dockerfile
docker-compose.yml
docker-compose.demo.yml   # 小队列演示覆盖配置
requirements.txt
```

## 用 Docker Compose 启动

```bash
# 生产/默认参数（队列 32、批 8）
docker compose up --build -d
docker compose logs -f
curl http://localhost:8000/health

# 演示提前结单与名额释放：小队列（4）、批 2、关闭凑批等待，便于稳定复现
docker compose -f docker-compose.yml -f docker-compose.demo.yml up --build -d
python tests/smoke_conclusion_only.py
```

可调参数（见 `docker-compose.yml` 的 environment）：

| 变量 | 默认 | 含义 |
| --- | --- | --- |
| `FEATURE_DIM` | 16 | 特征向量维度 |
| `EXPERT_BATCH_SIZE` | 8 | 每批最多条数 |
| `EXPERT_QUEUE_MAX` | 32 | 每个专家等候队列长度 |
| `BATCH_LINGER_MS` | 20 | 凑批等候毫秒数 |
| `INFERENCE_DELAY_MS` | 50 | 模拟推理耗时（毫秒） |
| `REINSPECT_THRESHOLD` | 0.5 | 复检分数门限 |

不用容器时的本地启动方式：

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## API 示例

### 1. 提交工件特征向量

普通请求（等齐两分，返回完整分数；`conclusion_only` 可省略）：

```bash
curl -sS -X POST http://localhost:8000/samples \
  -H 'Content-Type: application/json' \
  -d '{"vector": [0.12, -0.83, 1.47, 0.05, -1.21, 0.66, 0.39, -0.54,
                  0.91, -0.27, 1.10, -0.68, 0.33, 0.74, -1.02, 0.48]}'
```

分拣闸只取结论（加 `conclusion_only: true`，受理与排队规则不变）：

```bash
curl -sS -X POST http://localhost:8000/samples \
  -H 'Content-Type: application/json' \
  -d '{"vector": [0.12, -0.83, 1.47, 0.05, -1.21, 0.66, 0.39, -0.54,
                  0.91, -0.27, 1.10, -0.68, 0.33, 0.74, -1.02, 0.48],
       "conclusion_only": true}'
```

受理成功（HTTP 202）：

```json
{
  "sample_id": "8c01337039fb409bb1d2b7f352cc8911",
  "status": "queued",
  "conclusion_only": true,
  "selected_experts": [
    {"expert_id": 1, "raw_weight": 0.4714, "normalized_weight": 0.5463},
    {"expert_id": 0, "raw_weight": 0.3915, "normalized_weight": 0.4537}
  ],
  "queue_positions": {"1": 1, "0": 1}
}
```

目标队列满时拒收（HTTP 503，样本两边都未入队，可稍后重提）：

```json
{
  "detail": {
    "detail": "目标专家队列已满，样本被拒收（两边均未入队）",
    "busy_experts": [1],
    "selected_experts": [2, 1]
  }
}
```

### 2. 按号查分

```bash
curl -sS http://localhost:8000/samples/8c01337039fb409bb1d2b7f352cc8911
```

普通请求完成（两分齐全，含总分）：

```json
{
  "sample_id": "8c01337039fb409bb1d2b7f352cc8911",
  "status": "completed",
  "conclusion_only": false,
  "early_closed": false,
  "selected_experts": [1, 0],
  "expert_scores": [
    {"expert_id": 1, "score": 0.4702, "normalized_weight": 0.5463, "done": true},
    {"expert_id": 0, "score": 0.4268, "normalized_weight": 0.4537, "done": true}
  ],
  "final_score": 0.4505,
  "reinspect": false,
  "detail": null
}
```

conclusion_only 提前结单（缺失专家分与总分为 `null`，结论已固定）：

```json
{
  "sample_id": "ba04c5223ff74a7f97b52e27e3d56286",
  "status": "completed",
  "conclusion_only": true,
  "early_closed": true,
  "selected_experts": [0, 2],
  "expert_scores": [
    {"expert_id": 0, "score": 0.2638, "normalized_weight": 0.8675, "done": true},
    {"expert_id": 2, "score": null, "normalized_weight": 0.1325, "done": false}
  ],
  "final_score": null,
  "reinspect": false,
  "detail": "提前结单：仅凭专家 0 的分数 0.263835 即可确定复检结论，专家 2 的任务已撤回，其分数与总分留空"
}
```

若首份分数下结论仍有两种可能，样本会继续等齐两分，此时响应与普通完成形态一致
（`early_closed=false`、两个 `score` 与 `final_score` 都有值）。

### 3. 暂停 / 恢复专家

```bash
# 暂停专家 0：不再启动新批次，已入队样本保留；不经过专家 0 的样本照常出分
curl -sS -X POST http://localhost:8000/experts/0/pause \
  -H 'Content-Type: application/json' -d '{"paused": true}'

# 恢复专家 0：积压样本继续处理
curl -sS -X POST http://localhost:8000/experts/0/pause \
  -H 'Content-Type: application/json' -d '{"paused": false}'
```

### 4. 查看专家队列与批次状态

```bash
curl -sS http://localhost:8000/experts
```

```json
[
  {"expert_id": 0, "paused": false, "queue_depth": 0, "queue_max": 32,
   "batch_size": 8, "running_batch": false, "total_batches": 4, "total_samples": 6}
]
```

## 自测

```bash
pip install pytest httpx
PYTHONPATH=. pytest tests/ -v

# 端到端冒烟（需先在本机起好服务）：
EXPERT_QUEUE_MAX=4 EXPERT_BATCH_SIZE=2 BATCH_LINGER_MS=0 \
  uvicorn app.main:app --port 8000 &
python tests/smoke_http.py             # 暂停隔离 + 恢复排空
python tests/smoke_conclusion_only.py  # 提前结单 + 撤回释放等候名额
```

`tests/test_service.py` 中与本次改动相关的覆盖点：

- `test_early_verdict_math`：提前判定的区间数学（含 `[0,1]` 端点、阈值相等按 `>=`
  判复检），并枚举 50 组随机权重/分数与完整合成公式交叉验证；
- 提前结单：缺分与 `final_score` 留空、`early_closed=true`、结果冻结、被撤回队列无残留；
- 结论有两种可能：conclusion_only 也等齐两分，走完整加权分数；
- 普通请求：即使结论唯一也等齐两分，行为与旧版本完全一致；
- 撤回三分支：等候队列摘除（名额立即释放、其余保序）、凑批中摘除（不参与推理）、
  已开跑批次不打断（照常完成、迟到分数被丢弃）。

## 说明与限制

- 模型权重由固定随机种子生成，重启后完全可复现；当前为 NumPy 参考实现，
  如需替换为真实训练权重，只需替换 `app/models.py` 中矩阵的初始化方式。
- 样本与队列状态保存在进程内存中，重启即清空，未做持久化与水平扩展。
- 样本号使用 UUID4，按号查分是内存字典查找；长期运行需要外加存储与淘汰策略。
- 撤回只作用于“尚未开跑”的任务；若批次已开跑，该样本的推理算力不会被节省，
  但其分数不会再影响已提前固定的结论。
- 提前判定基于专家分数落在闭区间 `[0,1]` 的模型契约；若未来模型可能输出
  越界值，需要同步调整 `_early_verdict` 的区间计算。
