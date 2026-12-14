#!/usr/bin/env python
"""S3 审计补证（只读已有结果，不占 GPU）：逐种子表；仅双方成功局的 d2a；换块边界处跳变。
用法：python eval/supp_stats.py > results/S3/supp_stats.txt
"""
import glob
from pathlib import Path

import numpy as np

from aggregate import boot_task_cluster, boot_within_task, ci, load

R = Path(__file__).resolve().parent.parent / "results"
K = 10


def dirs(pat):
    d = sorted(glob.glob(str(R / f"{pat}_libero_*")))
    assert d, pat
    return d


def episodes(pat, delta):
    """load() 的行 + 由 actions/*.npz 算出的逐局指标。d2 模板同时覆盖换块前后两步的记为边界。"""
    ds = dirs(pat)
    rows = load(ds)
    act = {}
    for d in ds:
        suite = "libero_10" if d.endswith("libero_10") else "libero_spatial"
        for f in glob.glob(f"{d}/actions/*.npz"):
            t, s, _ = Path(f).stem.split("_")
            z = np.load(f)
            for i, init in enumerate(z["init"]):
                key = (suite, int(t[1:]), int(init), int(s[1:]))
                assert key not in act, (key, f)
                act[key] = z["action"][i, : int(z["steps"][i])].astype(float)
    for key, r in rows.items():
        a = act[key[:4]]
        assert len(a) == int(r["steps"]), key
        d1 = np.linalg.norm(np.diff(a, axis=0), axis=1)
        d2 = np.linalg.norm(np.diff(a, n=2, axis=0), axis=1)
        assert abs(d2.mean() - float(r["d2a"])) < 1e-4, (key, d2.mean(), r["d2a"])
        swaps = np.arange(K + delta, len(a) - 1, K)
        edge = np.zeros(len(d2), bool)
        edge[swaps - 2] = edge[swaps - 1] = True
        r["edge"], r["inner"], r["jump"] = d2[edge].mean(), d2[~edge].mean(), d1[swaps - 1].mean()
    return rows


def paired(x, y, metric, both_success=False):
    assert set(x) <= set(y) or set(y) <= set(x), "配对键不一致"   # 600 局臂与 300 局臂取共同初态 0-9
    rng = np.random.default_rng(0)
    bw, bt, means, ns = [], [], [], []
    for suite in ("libero_10", "libero_spatial"):
        diff = {}
        for k in sorted(set(x) & set(y)):
            if k[0] != suite or (both_success and not (int(x[k]["success"]) and int(y[k]["success"]))):
                continue
            diff.setdefault((k[1], k[2]), []).append(10 * (float(x[k][metric]) - float(y[k][metric])))
        flat = [v for vs in diff.values() for v in vs]
        w, t = boot_within_task(diff, rng), boot_task_cluster(diff, rng)
        bw.append(w), bt.append(t), means.append(np.mean(flat)), ns.append(len(flat))
        print(f"{metric},{suite},{len(flat)},{100 * means[-1]:+.2f},{ci(w)},{ci(t)}")
    print(f"{metric},equal_weight,{sum(ns)},{100 * np.mean(means):+.2f},{ci(np.mean(bw, 0))},{ci(np.mean(bt, 0))}")


ID = {"sync": "CAL2cpu/sync_id", "na": "CAL2cpu/na_id", "skip": "CAL2cpu/skip_id",
      "l0": "E5/l0_s*_skip4", "l1": "E5/l1_s*_skip4", "ours": "E3_2cpu/ours_s*_id", "a2": "E5/a2_skip4"}
runs = {"ID": {m: (p, 4) for m, p in ID.items()},
        "PARA": {m: (f"E3_2cpu/{'ours_s*' if m == 'ours' else m}_para", 4) for m in ("sync", "na", "skip", "ours")},
        "PERT": {m: (f"E3_2cpu/{'ours_s*' if m == 'ours' else m}_pert", 4) for m in ("sync", "na", "skip", "ours")}}
for d in (0, 2, 8):
    runs[f"D{d}"] = {"skip": (f"E4/skip_d{d}", d), "ours": (f"E4/ours_s*_d{d}", d)}
data = {c: {m: episodes(p, d) for m, (p, d) in g.items()} for c, g in runs.items()}

print("######## 逐种子成功率（%）；种子 = 评测种子，学习型方法与训练种子一一配对")
print("cond,method,suite,s1000,s2000,s3000,n_per_seed")
for c, g in data.items():
    for m, rows in g.items():
        for suite in ("libero_spatial", "libero_10"):
            v, n = [], []
            for s in (1000, 2000, 3000):
                z = [int(r["success"]) for k, r in rows.items() if k[0] == suite and k[3] == s]
                v.append(f"{100 * np.mean(z):.1f}"), n.append(len(z))
            assert len(set(n)) == 1, (c, m, suite, n)
            print(f"{c},{m},{suite},{','.join(v)},{n[0]}")

print("\n######## 逐种子配对差（两套件等权，pt）")
print("cond,pair,s1000,s2000,s3000")
for c, a, b in [("ID", "ours", "skip"), ("ID", "l0", "skip"), ("ID", "l1", "l0"), ("ID", "ours", "l1"),
                ("ID", "ours", "a2"), ("PARA", "ours", "skip"), ("PERT", "ours", "skip")]:
    x, y = data[c][a], data[c][b]
    v = [100 * np.mean([np.mean([int(x[k]["success"]) - int(y[k]["success"]) for k in set(x) & set(y) if k[0] == su and k[3] == s])
                        for su in ("libero_10", "libero_spatial")]) for s in (1000, 2000, 3000)]
    print(f"{c},{a}-{b}," + ",".join(f"{q:+.1f}" for q in v))

print("\n######## 动作指标配对差 ×1000（负=更平滑）。d2a=全轨迹二阶差分；edge/inner=换块处/其余处二阶差分；jump=换块处一阶差分")
for c, a, b in [("ID", "ours", "skip"), ("PARA", "ours", "skip"), ("PERT", "ours", "skip"), ("D0", "ours", "skip"),
                ("D2", "ours", "skip"), ("D8", "ours", "skip"), ("ID", "l0", "skip"), ("ID", "l1", "l0")]:
    x, y = data[c][a], data[c][b]
    for only in (False, True):
        print(f"\n== {c} {a}-{b} {'仅双方成功局' if only else '全部局'}")
        print("metric,suite,n,diff_x1000,ci95_within_task,ci95_task_cluster")
        for metric in ("d2a", "edge", "inner", "jump"):
            paired(x, y, metric, only)
    print(f"-- 绝对值均值（{c}，全部局）")
    for m in (a, b):
        print(m, {q: round(float(np.mean([float(r[q]) for r in data[c][m].values()])), 4) for q in ("d2a", "edge", "inner", "jump")})
