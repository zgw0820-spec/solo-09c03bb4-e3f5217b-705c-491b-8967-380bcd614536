"""端到端冒烟：conclusion_only 提前结单 + 撤回释放等候名额（对真实 uvicorn 发 HTTP）。

演示两件事：
1. 提前结单：暂停样本路由的第二顺位专家，让第一顺位先出分；只要结论在
   另一专家 [0,1] 任意给分下都唯一，样本立即 completed：缺失专家分与
   final_score 为 null，reinspect 已固定，另一专家的任务被撤回。
2. 名额释放：把专家队列填满制造 503，再靠一次提前结单撤回腾出等候位，
   随后同样路由的新样本立即被受理（不再 503）。

用法：先启动服务（docker compose up -d 或本地 uvicorn），再运行本脚本。
"""

import json
import random
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8000"
DIM = 16
THRESHOLD = 0.5


def _request(method, path, payload=None, retries=20):
    data = json.dumps(payload).encode() if payload is not None else None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                BASE + path, data=data,
                headers={"Content-Type": "application/json"}, method=method,
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            return json.loads(e.read()), e.code
        except (urllib.error.URLError, ConnectionRefusedError):
            time.sleep(0.25)
    raise RuntimeError("服务不可达")


def post(path, payload):
    return _request("POST", path, payload)


def get(path):
    return _request("GET", path)


def wait_status(sid, target, timeout=8.0):
    deadline = time.time() + timeout
    last = None
    while time.time() < deadline:
        last = get(f"/samples/{sid}")
        if last["status"] == target:
            return last
        time.sleep(0.05)
    raise AssertionError(f"{sid} 未进入 {target}，最后状态 {last}")


def _verdict_bounds(selected, weights, scores, first_expert):
    """复刻服务端提前判定：返回 (最低可能总分, 最高可能总分)。"""
    missing = next(e for e in selected if e != first_expert)
    w = dict(zip(selected, weights))
    base = w[first_expert] * scores[first_expert]
    return base, base + w[missing]


def _score_locally(vector):
    """无法直接访问模型时，通过普通请求拿到两位专家的分数。"""
    r = post("/samples", {"vector": vector})
    if isinstance(r, tuple):
        return None, r
    sid = r["sample_id"]
    st = wait_status(sid, "completed")
    weights = [x["normalized_weight"] for x in st["expert_scores"]]
    experts = [x["expert_id"] for x in st["expert_scores"]]
    scores = {x["expert_id"]: x["score"] for x in st["expert_scores"]}
    return (experts, weights, scores, sid), None


def main():
    experts_now = get("/experts")
    queue_max = experts_now[0]["queue_max"]
    # 确保从干净的“全部运行中”状态开始，不依赖服务重启后的默认状态
    for e in experts_now:
        post(f"/experts/{e['expert_id']}/pause", {"paused": False})
    print(f"队列容量 EXPERT_QUEUE_MAX={queue_max}，阈值 REINSPECT_THRESHOLD={THRESHOLD}")

    rng = random.Random(42)

    # ---------- 场景 1：提前结单 ----------
    print("\n== 场景 1：conclusion_only 提前结单 ==")
    target = None
    for _ in range(300):
        v = [rng.gauss(0, 1) for _ in range(DIM)]
        info, err = _score_locally(v)
        if err is not None:
            time.sleep(0.1)
            continue
        selected, weights, scores, _ = info
        first_expert = selected[0]
        low, high = _verdict_bounds(selected, weights, scores, first_expert)
        unique = low >= THRESHOLD or high < THRESHOLD
        if unique:
            target = (v, selected, weights, scores, first_expert, low, high)
            break
    assert target is not None, "没找到首专家出分后结论唯一的向量"
    v, selected, weights, scores, first_expert, low, high = target
    missing_expert = next(e for e in selected if e != first_expert)
    print(f"选中路由专家 {selected}，归一化权重 {[round(x, 4) for x in weights]}")
    print(f"第一顺位专家 {first_expert} 分数 {scores[first_expert]:.4f}；"
          f"另一专家取 [0,1] 时总分区间 [{low:.4f}, {high:.4f}]，结论唯一")

    # 暂停第二顺位专家，保证第一顺位先出分（脚本自洽，不依赖默认状态）
    post(f"/experts/{missing_expert}/pause", {"paused": True})
    r = post("/samples", {"vector": v, "conclusion_only": True})
    assert not isinstance(r, tuple), r
    sid = r["sample_id"]
    print(f"已受理 conclusion_only 样本 {sid}")
    st = wait_status(sid, "completed")
    print("提前结单查询结果:")
    print(json.dumps(st, ensure_ascii=False, indent=2))
    assert st["early_closed"] is True, "应标记提前结单"
    assert st["final_score"] is None, "总分必须留空"
    items = {x["expert_id"]: x for x in st["expert_scores"]}
    assert items[first_expert]["done"] and items[first_expert]["score"] is not None
    assert not items[missing_expert]["done"] and items[missing_expert]["score"] is None
    assert isinstance(st["reinspect"], bool)
    expected = low >= THRESHOLD
    assert st["reinspect"] is expected

    # 恢复后再查，结果固定不变（迟到分数不改写）
    post(f"/experts/{missing_expert}/pause", {"paused": False})
    time.sleep(0.6)
    frozen = get(f"/samples/{sid}")
    assert frozen["reinspect"] == st["reinspect"]
    assert frozen["final_score"] is None
    assert frozen["early_closed"] is True
    print("恢复被撤回专家后再次查询：结论与留空字段保持不变（结果已冻结）")

    # ---------- 场景 2：撤回释放等候名额 ----------
    print("\n== 场景 2：撤回等候队列任务，名额立即可用 ==")
    pair = set(selected)

    # 2.1 先在专家都运行时，探测出足够多“首专家出分即结论唯一”、
    #     且路由顺序也一致的向量（模型确定性，同向量重提分数相同）
    unique_vectors = []
    while len(unique_vectors) < queue_max + 2:
        vv = [rng.gauss(0, 1) for _ in range(DIM)]
        info, err = _score_locally(vv)
        if err is not None:
            time.sleep(0.1)
            continue
        routed, w, sc, _ = info
        # 要求路由专家对相同且门控排序一致（第一顺位专家固定为 first_expert），
        # 因为演示中第二顺位专家会被暂停，必然由第一顺位先出分
        if routed != selected:
            continue
        low, high = _verdict_bounds(routed, w, sc, routed[0])
        if low >= THRESHOLD or high < THRESHOLD:
            unique_vectors.append(vv)
    print(f"已探测 {len(unique_vectors)} 条结论唯一且同路由的确定性向量")
    # 等探测期间提交的样本全部排空，避免残留占用队列名额
    drain_deadline = time.time() + 10.0
    while time.time() < drain_deadline:
        stats = get("/experts")
        if all(e["queue_depth"] == 0 and not e["running_batch"] for e in stats):
            break
        time.sleep(0.1)

    # 2.2 暂停目标专家对，循环重提这些向量，直到同路由请求被 503 拒收。
    #     注意：暂停只阻止新批次，消费者阻塞在 get() 上会先领走一条进入
    #     暂停等待（_active_items），因此队列深度可能比受理条数少 1。
    for e in selected:
        post(f"/experts/{e}/pause", {"paused": True})
    filler_ids = []
    rejected = None
    for i in range(queue_max * 4):
        vv = unique_vectors[i % len(unique_vectors)]
        r = post("/samples", {"vector": vv, "conclusion_only": True})
        if isinstance(r, tuple):
            detail, code = r
            assert code == 503
            if set(detail["detail"]["selected_experts"]) == pair:
                rejected = r
                break
            continue
        assert [x["expert_id"] for x in r["selected_experts"]] == selected
        filler_ids.append(r["sample_id"])
    assert rejected is not None and filler_ids, "目标队列应被填满并出现 503"
    depth_full = {e["expert_id"]: e["queue_depth"] for e in get("/experts")}
    print(f"受理 {len(filler_ids)} 条后同路由请求被 503 拒收；填满时队列深度:",
          depth_full)
    assert depth_full[first_expert] >= queue_max - 1
    assert depth_full[missing_expert] >= queue_max - 1

    # 2.4 恢复第一顺位专家（第二顺位仍暂停）：每条样本出分即提前结单，
    #     撤回第二顺位队列里的对应任务，等候位被立即释放
    post(f"/experts/{first_expert}/pause", {"paused": False})
    deadline = time.time() + 10.0
    while time.time() < deadline:
        depth_missing = next(
            e["queue_depth"] for e in get("/experts")
            if e["expert_id"] == missing_expert
        )
        if depth_missing == 0:
            break
        time.sleep(0.1)
    depth_revoked = {e["expert_id"]: e["queue_depth"] for e in get("/experts")}
    print("撤回后各专家队列深度:", depth_revoked)
    assert depth_revoked[missing_expert] == 0, "被撤回专家的等候队列应被清空"
    # 所有填充样本都已提前结单且结果冻结
    for fid in filler_ids:
        st = get(f"/samples/{fid}")
        assert st["status"] == "completed" and st["early_closed"] is True
        assert st["final_score"] is None

    # 2.5 腾出的等候位立即可用：同样路由的新样本受理成功（2.3 时只会 503）
    freed_sid = None
    for _ in range(200):
        vv = [rng.gauss(0, 1) for _ in range(DIM)]
        rr = post("/samples", {"vector": vv, "conclusion_only": True})
        if (
            not isinstance(rr, tuple)
            and {x["expert_id"] for x in rr["selected_experts"]} == pair
        ):
            freed_sid = rr["sample_id"]
            break
    assert freed_sid is not None, "撤回腾出的等候位应让新样本立即受理成功"
    print(f"新样本 {freed_sid} 受理成功（此前同路由请求只会 503）")

    # 收尾：恢复全部专家，排空队列
    for e in selected:
        post(f"/experts/{e}/pause", {"paused": False})
    wait_status(freed_sid, "completed", timeout=8.0)
    time.sleep(0.5)
    final_experts = get("/experts")
    print("排空后队列深度:", {e["expert_id"]: e["queue_depth"] for e in final_experts})
    assert all(e["queue_depth"] == 0 for e in final_experts)
    print("\n全部断言通过：提前结单、缺分留空、结果冻结、名额释放均符合预期。")


if __name__ == "__main__":
    main()
