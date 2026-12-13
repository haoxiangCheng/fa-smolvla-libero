"""Δ=0 一致性门禁：native（LeRobot 默认队列）、NA Δ0、Skip Δ0 动作逐步一致；
另查 NA Δ=4 前 k=10 步与之逐步一致、恰在第 k 步分叉
（t=k 时 Δ=0 换新块，Δ=4 仍执行旧块；见 test_async.py）。通过则写 <root>/PASS。
用法：check_delta0.py <root>，root 下含 native/ na0/ skip0/ na4/。
"""
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])


def load(name):
    files = sorted((root / name / "actions").glob("*.npz"))
    assert files, f"{name} 无动作记录"
    return {f.name: np.load(f) for f in files}


K = 10
ref, ok, diverged = load("native"), True, False
for name in ("na0", "skip0", "na4"):
    other = load(name)
    assert other.keys() == ref.keys()
    for f, r in ref.items():
        a, b = r["action"], other[f]["action"]
        for i, n in enumerate(r["steps"]):
            m = int(other[f]["steps"][i])
            if name == "na4":
                q = min(n, m)
                d = np.flatnonzero((a[i, :q] != b[i, :q]).any(axis=1))
                same = d.size > 0 and d[0] == K
                diverged = True
            else:
                same = n == m and np.array_equal(a[i, :n], b[i, :n])
            if not same:
                q = min(n, m)
                bad = np.flatnonzero((a[i, :q] != b[i, :q]).any(axis=1))
                print(f"FAIL {name} {f} env={i} steps={n}/{m} 首个分歧步={bad[:1]} "
                      f"最大差={np.abs(a[i, :q] - b[i, :q]).max():.2e}")
                ok = False
assert diverged, "NA Δ=4 与 Δ=0 全程一致，延迟未生效"
if not ok:
    raise SystemExit(1)
(root / "PASS").write_text("ok\n")
print("delta0 gate PASS")
