#!/usr/bin/env python
"""T1a（分辨率对等）与 T1b（改写拆解）配对统计。只读 episodes.csv，不占 GPU，不启动评测。

用法：.env/bin/python eval/t1_stats.py [--out results/T1/t1ab_stats.txt]

口径（与 aggregate.py / supp_stats.py 一致）：
  配对键 = (suite, task_id, init_state, seed)；差值 = 前者成功率 - 后者成功率，单位百分点(pt)。
  区间 = 任务聚类自助 95%（B=10000, seed=0；同 aggregate.boot_task_cluster）。
  两套件 = 各套件单独算，再等权平均（点=两套件点估计均值，区间=两条自助分布按重复编号均值）。
  ACT-L = E3/act_s{1000,2000,3000}_id_*：逐种子配对，点=3 个种子差的均值（每种子局数相同，等于全部配对的均值），
          区间=任务聚类自助，每个任务簇含该任务 3 个种子×10 初态的全部配对局。
  随机流：每个比较项重置一次 rng(seed=0)，两套件依次（libero_10 → libero_spatial）连续抽，不再逐套件重置。
  修订（2026-12-16，Codex A02 发现）：初版对三个种子分别抽任务（把同一任务在不同种子上的相关拆开），
  且两套件各自重置 rng 使两套件抽到同一组任务编号；两处均已改。点估计不变，区间变化见 results/T1/t1ab_stats.txt。
  对照 E3/sync_id_*、E3/skip_id_*、act_* 只取 init_state < 10。
"""
import argparse
import csv
import glob
from pathlib import Path

import numpy as np

from aggregate import boot_task_cluster, ci

R = Path(__file__).resolve().parent.parent / "results"
B, SEED = 10000, 0
SEEDS = (1000, 2000, 3000)
SUITES = ("libero_10", "libero_spatial")
EXPECTED = 300
UNKNOWN = "机器未知(无 host.txt)"


def dirs(pat):
    d = sorted(glob.glob(str(R / pat)))
    if not d:
        raise SystemExit(f"缺数据【待核实】：{pat}")
    return d


def load(ds, init_max=None):
    rows = {}
    for d in ds:
        with open(Path(d) / "episodes.csv", newline="") as f:
            for r in csv.DictReader(f):
                if init_max is not None and int(r["init_state"]) >= init_max:
                    continue
                key = (r["suite"], int(r["task_id"]), int(r["init_state"]), int(r["seed"]))
                if key in rows:
                    raise SystemExit(f"重复局 {key} @ {d}")
                rows[key] = r
    return rows


def host_of(d):
    p = Path(d) / "host.txt"
    return p.read_text().splitlines()[0].strip() if p.exists() else UNKNOWN


def machine_of(ds):
    hs = {host_of(d) for d in ds}
    if len(hs) == 1:
        h = hs.pop()
        return h if h != UNKNOWN else "机器未知(无 host.txt；推断 lab-wsl)"
    return "多机/未知: " + "; ".join(sorted(hs))


def machine_pair(xn, yn, src):
    hx, hy = {host_of(d) for d in src[xn]}, {host_of(d) for d in src[yn]}
    if hx == hy == {UNKNOWN}:
        return "同机(推断 lab-wsl；两臂均无 host.txt)"
    if len(hx) == 1 and len(hy) == 1:
        ax, ay = next(iter(hx)), next(iter(hy))
        if ax != UNKNOWN and ay != UNKNOWN:
            return "同机" if ax == ay else f"跨机({ax} vs {ay})"
    return "机器未知"


def pair(x, y, suite):
    keys = [k for k in sorted(x) if k[0] == suite and k in y]
    diff, up, down = {}, 0, 0
    for k in keys:
        sx, sy = int(x[k]["success"]), int(y[k]["success"])
        diff.setdefault((k[1], k[2]), []).append(sx - sy)
        if sx and not sy:
            up += 1
        elif sy and not sx:
            down += 1
    return keys, diff, up, down


def stat(diff, rng):
    flat = [v for vs in diff.values() for v in vs]
    return dict(pt=100 * float(np.mean(flat)), boot=boot_task_cluster(diff, rng), n=len(flat))


def pair_act(act, y, suite, rng):
    """逐种子配对，再按种子等权平均。"""
    keys = [k for k in sorted(act) if k[0] == suite and k in y]
    by_seed = {s: {} for s in SEEDS}
    ups = {s: 0 for s in SEEDS}
    downs = {s: 0 for s in SEEDS}
    for k in keys:
        sx, sy = int(act[k]["success"]), int(y[k]["success"])
        by_seed[k[3]].setdefault((k[1], k[2]), []).append(sx - sy)
        if sx and not sy:
            ups[k[3]] += 1
        elif sy and not sx:
            downs[k[3]] += 1
    seed, pooled = {}, {}
    for s in SEEDS:
        if not by_seed[s]:
            raise SystemExit(f"ACT-L 种子 {s} 无配对【待核实】：{suite}")
        flat = [v for vs in by_seed[s].values() for v in vs]
        seed[s] = dict(pt=100 * float(np.mean(flat)), n=len(flat), up=ups[s], down=downs[s])
        for k, vs in by_seed[s].items():
            pooled.setdefault(k, []).extend(vs)
    boot = boot_task_cluster(pooled, rng)  # 任务簇含 3 个种子的全部局
    return keys, dict(pt=float(np.mean([seed[s]["pt"] for s in SEEDS])), boot=boot,
                      up=sum(ups.values()), down=sum(downs.values()), seed=seed)


def arm_pct(rows, suite):
    z = [int(r["success"]) for k, r in rows.items() if k[0] == suite]
    return (100 * float(np.mean(z)) if z else float("nan")), len(z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    src = {
        "sync256": dirs("T1/sync256_id_*"),
        "skip256": dirs("T1/skip256_id_*"),
        "sync360": dirs("E3/sync_id_*"),
        "skip360": dirs("E3/skip_id_*"),
        "actL": dirs("E3/act_s*_id_*"),
    }
    arms = {
        "sync256": load(src["sync256"]),
        "skip256": load(src["skip256"]),
        "sync360": load(src["sync360"], 10),
        "skip360": load(src["skip360"], 10),
        "actL": load(src["actL"], 10),
    }
    tb_src = {m: dirs(f"T1/para_{m}_libero_spatial")
              for m in ("identity", "tail", "mainclause", "neutral")}
    tb_src["sync"] = dirs("E3/sync_id_libero_spatial")
    tb = {m: load(ds, 10 if m == "sync" else None) for m, ds in tb_src.items()}

    out = []
    p = out.append
    p("# T1a/T1b 配对统计（只读 episodes.csv；B=10000，seed=0；任务聚类自助 95%）")
    p("# 配对键=(suite,task_id,init_state,seed)；差值=前者−后者，单位百分点(pt)。")
    p("# 机器：T1 与 E3 ID/ACT 目录均无 host.txt →「机器未知」；按 queue/done 作业号")
    p("#   57–68（E3 ID/ACT）与 100–107（T1）以及 config policy_path=/home/hao 推断两臂均为 lab-wsl，")
    p("#   表中标「同机(推断 lab-wsl)」。E3_2cpu 的 host.txt=2cpu（本表未用其对照）。")
    p("# ACT-L：E3/act_s{1000,2000,3000}_id_*（每种子 100 局/套件）；逐种子配对后取种子均值，")
    p("#   区间=任务聚类自助（任务簇含 3 个种子×10 初态）；每个比较项一条 rng(0)，两套件依次连续抽；")
    p("#   ACT 行的 up/down 为 3 个种子合计（300 对），逐种子计数见下节。")
    p("#   等权合并行：点=逐套件点估计均值，区间=逐套件自助分布按重复编号均值。")
    p("# T1b 只有 libero_spatial 一套件（无第二套件），因此不出等权合并行。")

    p("\n== 各臂（逐套件；success_pct 为该臂全部配对键上的成功率）")
    p("arm,suite,n,success_pct,machine")
    for name, rows in arms.items():
        for su in SUITES:
            pct, n = arm_pct(rows, su)
            p(f"{name},{su},{n},{pct:.1f},{machine_of(src[name])}")

    p("\n== T1a 配对差（前者−后者；up=0→1，down=1→0）")
    p("comparison,suite,n_pairs,success_x_pct,success_y_pct,diff_pt,up(0->1),down(1->0),ci95_task_cluster,machine")
    t1a = [("act-sync256", "ACT-L − Sync@256", "actL", "sync256", True),
           ("act-skip256", "ACT-L − Skip@256", "actL", "skip256", True),
           ("sync256-sync360", "Sync@256 − Sync@360", "sync256", "sync360", False),
           ("skip256-skip360", "Skip@256 − Skip@360", "skip256", "skip360", False)]
    for label, _desc, xn, yn, is_act in t1a:
        x, y = arms[xn], arms[yn]
        res, pts, boots = [], [], []
        rng = np.random.default_rng(SEED)  # 每个比较项一条随机流，两套件连续抽（修订前逐套件重置）
        for su in SUITES:
            if is_act:
                keys, r = pair_act(x, y, su, rng)
                r["per_seed"] = True
            else:
                keys, diff, up, down = pair(x, y, su)
                r = stat(diff, rng)
                r.update(up=up, down=down, per_seed=False)
            sx, _ = arm_pct(x, su)
            sy, _ = arm_pct(y, su)
            p(f"{label},{su},{len(keys)},{sx:.1f},{sy:.1f},{r['pt']:+.1f},{r['up']},{r['down']},"
              f"{ci(r['boot'])},{machine_pair(xn, yn, src)}")
            res.append((su, len(keys), r))
            pts.append(r["pt"])
            boots.append(r["boot"])
        # 等权合并：点=两套件点均值；区间=两套件自助按重复编号均值
        p(f"{label},equal_weight,-,-,-,{np.mean(pts):+.1f},-,-,"
          f"{ci(np.mean(boots, axis=0))},{machine_pair(xn, yn, src)}")

    p("\n== ACT-L 逐种子配对差（pt）")
    p("comparison,suite,seed,n,diff_pt,up(0->1),down(1->0)")
    for label, xn, yn in [("act-sync256", "actL", "sync256"), ("act-skip256", "actL", "skip256")]:
        for su in SUITES:
            _, r = pair_act(arms[xn], arms[yn], su, np.random.default_rng(SEED))
            for s in SEEDS:
                q = r["seed"][s]
                p(f"{label},{su},{s},{q['n']},{q['pt']:+.1f},{q['up']},{q['down']}")

    p("\n== T1b 配对差（libero_spatial；identity−sync 为闸门复算）")
    p("comparison,suite,n_pairs,success_x_pct,success_y_pct,diff_pt,up(0->1),down(1->0),ci95_task_cluster,machine")
    t1b = [("identity-sync", "identity − sync_id", "identity", "sync"),
           ("tail-neutral", "tail − neutral", "tail", "neutral"),
           ("mainclause-identity", "mainclause − identity", "mainclause", "identity"),
           ("tail-identity", "tail − identity", "tail", "identity"),
           ("neutral-identity", "neutral − identity", "neutral", "identity")]
    for label, _desc, xn, yn in t1b:
        su = "libero_spatial"
        keys, diff, up, down = pair(tb[xn], tb[yn], su)
        r = stat(diff, np.random.default_rng(SEED))
        sx, _ = arm_pct(tb[xn], su)
        sy, _ = arm_pct(tb[yn], su)
        p(f"{label},{su},{len(keys)},{sx:.1f},{sy:.1f},{r['pt']:+.1f},{up},{down},"
          f"{ci(r['boot'])},{machine_pair_tb(xn, yn, tb_src)}")

    p("\n== n 核对（期望：T1a 每套件每臂 300；T1b 每臂 300）")
    p("arm,suite,n,expected,ok")
    for name in ("sync256", "skip256", "sync360", "skip360", "actL"):
        for su in SUITES:
            _, n = arm_pct(arms[name], su)
            p(f"{name},{su},{n},{EXPECTED},{'OK' if n == EXPECTED else 'MISMATCH'}")
    for name, rows in tb.items():
        _, n = arm_pct(rows, "libero_spatial")
        p(f"t1b_{name},libero_spatial,{n},{EXPECTED},{'OK' if n == EXPECTED else 'MISMATCH'}")

    txt = "\n".join(out) + "\n"
    if a.out:
        Path(a.out).write_text(txt)
        print(f"wrote {a.out}")
    else:
        print(txt, end="")


def machine_pair_tb(xn, yn, src):
    hx = {host_of(d) for d in src[xn]}
    hy = {host_of(d) for d in src[yn]}
    if hx == hy == {UNKNOWN}:
        return "同机(推断 lab-wsl；两臂均无 host.txt)"
    if len(hx) == 1 and len(hy) == 1:
        ax, ay = next(iter(hx)), next(iter(hy))
        if ax != UNKNOWN and ay != UNKNOWN:
            return "同机" if ax == ay else f"跨机({ax} vs {ay})"
    return "机器未知"


if __name__ == "__main__":
    main()