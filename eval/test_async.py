"""AsyncExecutor 时序单测（假策略，纯下标逻辑）。运行：.env/bin/python eval/test_async.py"""
import torch

from async_executor import AsyncExecutor

K, H, T = 10, 50, 47


class Fake:
    """第 n 次请求的块：chunk[0, i] = (请求时刻, 块内索引)。"""
    def reset(self):
        self.n = 0

    def predict_action_chunk(self, batch):
        t = self.n * K
        self.n += 1
        return torch.tensor([[[t, i] for i in range(H)]])


def run(method, delta):
    ex = AsyncExecutor(Fake(), method, delta, K, H)
    return [tuple(ex.select_action({})[0].tolist()) for _ in range(T)]


def expected(method, delta):
    out = []
    for t in range(T):
        ready = [r for r in range(K, T, K) if r + delta <= t]   # 已换入的请求
        r = ready[-1] if ready else 0
        i = t - r - (delta if method == "na" and r else 0)
        out.append((r, i))
    return out


for delta in (0, 2, 4, 8):
    for method in ("na", "skip"):
        assert run(method, delta) == expected(method, delta), (method, delta)
assert run("na", 0) == run("skip", 0) == run("sync", 0)
# 手算抽查 Δ=4：t=13 仍是首块第 13 项；t=14 换入 r=10 的块
assert run("na", 4)[13:15] == [(0, 13), (10, 0)]
assert run("skip", 4)[13:15] == [(0, 13), (10, 4)]
for bad in (("sync", 4), ("na", 10)):
    try:
        AsyncExecutor(Fake(), *bad, K, H)
    except AssertionError:
        continue
    raise SystemExit(f"应拒绝 {bad}")
# in_flight 给出的动作必须等于随后 Δ 步实际执行的动作
for method in ("na", "skip"):
    for delta in (2, 4, 8):
        ex = AsyncExecutor(Fake(), method, delta, K, H)
        seen, done = {}, []
        for t in range(T):
            f = ex.in_flight()
            if f is not None:
                seen[t] = [tuple(x) for x in f[0].tolist()]
            done.append(tuple(ex.select_action({})[0].tolist()))
        assert sorted(seen) == list(range(K, T, K))
        for t, acts in seen.items():
            assert acts[: len(done[t : t + delta])] == done[t : t + delta], (method, delta, t)
print("test_async OK")
