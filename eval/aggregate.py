#!/usr/bin/env python
"""配对统计（plan §6）。只读 episodes.csv，不占 GPU。

用法：aggregate.py --run sync=DIR [DIR...] --run na=DIR... --pair na:sync --pair skip:na
同一方法的多个 DIR（各套件/各种子）合并；按 (suite, task_id, init_state, seed[, instruction, perturbation]) 配对。
差值 = 前者 - 后者，单位百分点。
  主区间：任务内对 (task, init) 整簇自助重采样（分层）；
  泛化区间：按任务整簇重采样；
  两套件：各自计算后等权平均。
"""
import argparse
import csv
from math import comb
from pathlib import Path

import numpy as np

B, SEED = 10000, 0
OPTIONAL_KEYS = ("instruction", "perturbation")


def load(dirs):
    rows = {}
    for d in dirs:
        with open(Path(d) / "episodes.csv", newline="") as f:
            for r in csv.DictReader(f):
                key = (r["suite"], int(r["task_id"]), int(r["init_state"]), int(r["seed"]),
                       *(r.get(k, "") for k in OPTIONAL_KEYS))
                if key in rows:
                    raise SystemExit(f"重复局 {key} @ {d}")
                rows[key] = r
    return rows


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def boot_within_task(diff, rng):
    """diff: {(task, init): [逐局差值]}。返回 B 个重采样均值。"""
    tasks = sorted({t for t, _ in diff})
    total, count = np.zeros(B), np.zeros(B)
    for t in tasks:
        cl = [diff[k] for k in sorted(diff) if k[0] == t]
        s = np.array([sum(x) for x in cl], float)
        n = np.array([len(x) for x in cl], float)
        idx = rng.integers(len(cl), size=(B, len(cl)))
        total += s[idx].sum(1)
        count += n[idx].sum(1)
    return total / count


def boot_task_cluster(diff, rng):
    tasks = sorted({t for t, _ in diff})
    s = np.array([sum(sum(v) for k, v in diff.items() if k[0] == t) for t in tasks], float)
    n = np.array([sum(len(v) for k, v in diff.items() if k[0] == t) for t in tasks], float)
    idx = rng.integers(len(tasks), size=(B, len(tasks)))
    return s[idx].sum(1) / n[idx].sum(1)


def ci(x):
    lo, hi = np.percentile(x, [2.5, 97.5])
    return f"[{100 * lo:+.1f}, {100 * hi:+.1f}]"


def continuous(rx, ry, rng):
    """连续指标的配对差（逐局 d2a 之差，×1000；区间做法同成功率）。"""
    print("suite,n,diff_x1000,ci95_within_task,ci95_task_cluster")
    boots_w, boots_t, means = [], [], []
    for suite in sorted({k[0] for k in rx}):
        diff = {}
        for k in sorted(rx):
            if k[0] == suite:
                diff.setdefault((k[1], k[2]), []).append(10 * (float(rx[k]["d2a"]) - float(ry[k]["d2a"])))
        flat = [v for vs in diff.values() for v in vs]
        w, t = boot_within_task(diff, rng), boot_task_cluster(diff, rng)
        boots_w.append(w)
        boots_t.append(t)
        means.append(np.mean(flat))
        print(f"{suite},{len(flat)},{100 * means[-1]:+.2f},{ci(w)},{ci(t)}")
    if len(means) > 1:
        print(f"equal_weight,-,{100 * np.mean(means):+.2f},{ci(np.mean(boots_w, 0))},{ci(np.mean(boots_t, 0))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", nargs="+", required=True, metavar="NAME=DIR")
    ap.add_argument("--pair", action="append", default=[], metavar="A:B")
    ap.add_argument("--metric", default="success", choices=["success", "d2a"], help="d2a：动作不连续度，报原单位×1000")
    a = ap.parse_args()

    data = {}
    for group in a.run:
        name, first = group[0].split("=", 1)
        data[name] = load([first, *group[1:]])

    print("== 各方法（逐套件）")
    print("method,suite,n,success_pct,queue_empty,mean_d2a,mean_steps_success,vlm_calls_per_100steps")
    for name, rows in data.items():
        for suite in sorted({k[0] for k in rows}):
            rs = [r for k, r in rows.items() if k[0] == suite]
            ok = [float(r["steps"]) for r in rs if int(r["success"])]
            qe = sum(int(float(r.get("queue_empty") or 0)) for r in rs)
            d2a = np.mean([float(r["d2a"]) for r in rs if r.get("d2a")])
            calls = 100 * sum(float(r.get("requests") or 0) for r in rs) / sum(float(r["steps"]) for r in rs)
            print(f"{name},{suite},{len(rs)},{100 * np.mean([int(r['success']) for r in rs]):.1f},"
                  f"{qe},{d2a:.4f},{np.mean(ok) if ok else float('nan'):.1f},{calls:.2f}")

    for pair in a.pair:
        x, y = pair.split(":")
        rx, ry = data[x], data[y]
        if set(rx) != set(ry):
            raise SystemExit(f"{pair} 配对键不一致：仅{x} {len(set(rx) - set(ry))}，仅{y} {len(set(ry) - set(rx))}")
        rng = np.random.default_rng(SEED)
        print(f"\n== {x} - {y}")
        if a.metric == "d2a":
            continuous(rx, ry, rng)
            continue
        print("suite,n,diff_pt,x_only,y_only,discordant_rate,mcnemar_p,ci95_within_task,ci95_task_cluster")
        boots_w, boots_t, means, disc = [], [], [], []
        for suite in sorted({k[0] for k in rx}):
            diff, b, c = {}, 0, 0
            for k in sorted(rx):
                if k[0] != suite:
                    continue
                sx, sy = int(rx[k]["success"]), int(ry[k]["success"])
                diff.setdefault((k[1], k[2]), []).append(sx - sy)
                b += sx > sy
                c += sx < sy
            flat = [v for vs in diff.values() for v in vs]
            w, t = boot_within_task(diff, rng), boot_task_cluster(diff, rng)
            boots_w.append(w)
            boots_t.append(t)
            means.append(np.mean(flat))
            disc.append((b + c) / len(flat))
            print(f"{suite},{len(flat)},{100 * means[-1]:+.1f},{b},{c},{disc[-1]:.3f},{mcnemar_p(b, c):.3g},{ci(w)},{ci(t)}")
        if len(means) > 1:
            print(f"equal_weight,-,{100 * np.mean(means):+.1f},-,-,{np.mean(disc):.3f},-,"
                  f"{ci(np.mean(boots_w, 0))},{ci(np.mean(boots_t, 0))}")


if __name__ == "__main__":
    main()
