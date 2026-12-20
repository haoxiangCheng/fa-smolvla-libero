#!/usr/bin/env python
"""报告用图。只读 results/，缺数据的格子标“待回传”，不补数。

用法（项目根）：python eval/make_figures.py --out results/figures
成功率一律取 init_state < 10 的局（300 局/套件），误差线为单组 Wilson 95% 区间；
方法间差值的推断以 eval/aggregate.py 的配对区间为准，不看误差线是否重叠。
"""
import argparse, csv, glob, math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import yaml

# 本机只有可变字重的 Noto Sans SC，matplotlib 会渲染成最细字重，先固化一个 Regular 实例
_vf = Path.home() / ".local/share/fonts/NotoSansSC-VF.ttf"
_static = Path.home() / ".cache/vla-hw3/NotoSansSC-Regular.ttf"
if _vf.exists() and not _static.exists():
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont
    _static.parent.mkdir(parents=True, exist_ok=True)
    instantiateVariableFont(TTFont(_vf), {"wght": 400}, updateFontNames=True).save(_static)
if _static.exists():
    font_manager.fontManager.addfont(str(_static))
plt.rcParams.update({
    "font.family": ["Noto Sans SC", "DejaVu Sans"], "font.size": 14, "axes.unicode_minus": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": "#e5e5e5", "axes.axisbelow": True, "legend.frameon": False,
})
COLOR = {"Sync": "#257de0", "NA": "#f47230", "Skip": "#00b894", "ACT-L": "#6a4ce2", "Ours": "#ec4647"}
SUITES = {"libero_spatial": "LIBERO-Spatial", "libero_10": "LIBERO-Long"}
OUT = Path()


def load(*patterns):
    rows = []
    for p in patterns:
        for d in sorted(glob.glob(p)):
            f = Path(d) / "episodes.csv"
            if f.exists():
                with open(f, newline="") as h:
                    rows += [r for r in csv.DictReader(h) if int(r["init_state"]) < 10]
    return rows


def rate(rows):
    """(成功率%, 下误差, 上误差, n)；无数据返回 None。"""
    n = len(rows)
    if not n:
        return None
    p, z = sum(int(r["success"]) for r in rows) / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * p, 100 * max(0, p - c + h), 100 * max(0, c + h - p), n


def bars(ax, groups, series, data, colors, width=0.8):
    """data[(group, series)] = rate() 结果。"""
    w = width / len(series)
    for j, s in enumerate(series):
        for i, g in enumerate(groups):
            x = i - width / 2 + (j + 0.5) * w
            v = data.get((g, s))
            if v is None:
                ax.text(x, 3, "待回传", ha="center", va="bottom", fontsize=10, color="#888", rotation=90)
                continue
            ax.bar(x, v[0], w * 0.92, color=colors[s], label=s if i == 0 else None)
            ax.errorbar(x, v[0], yerr=[[v[1]], [v[2]]], color="#333", lw=1.2, capsize=3)
            ax.text(x, v[0] + v[2] + 1.2, f"{v[0]:.1f}", ha="center", va="bottom", fontsize=11)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_ylim(0, 108)


def legend(fig, ax_list, y=0.94):
    seen = {}
    for ax in ax_list:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(seen.values(), seen.keys(), loc="upper center", ncol=len(seen), bbox_to_anchor=(0.5, y))


def save(fig, name, title, note):
    fig.suptitle(title, fontsize=18, y=0.985)
    fig.text(0.01, 0.01, note, fontsize=10, color="#555")
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    print(name)


def new(ncols=1, **kw):
    fig, ax = plt.subplots(1, ncols, figsize=(12.8, 7.2), **kw)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.83, bottom=0.11, wspace=0.12)
    return fig, ax


def e0():
    names = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    groups = ["Spatial", "Object", "Goal", "Long(10)"]
    s_main, s_ref = "主底座（执行 10 步）", "参照权重（默认执行 1 步）"
    series = [s_main, s_ref]
    data = {}
    for g, s in zip(groups, names):
        data[g, s_main] = rate(load(f"results/E0/main_{s}"))
    data["Spatial", s_ref] = rate(load("results/E0/reference_libero_spatial"))
    fig, ax = new()
    w = 0.38
    for i, g in enumerate(groups):
        for j, s in enumerate(series):
            v = data.get((g, s))
            if v is None:
                continue
            x = i + (j - 0.5) * w if (g, s_ref) in data else i
            ax.bar(x, v[0], w * 0.92, color=["#257de0", "#f47230"][j], label=s if i == 0 else None)
            ax.errorbar(x, v[0], yerr=[[v[1]], [v[2]]], color="#333", lw=1.2, capsize=3)
            ax.text(x, v[0] + v[2] + 1.2, f"{v[0]:.1f}", ha="center", va="bottom")
    ax.set_xticks(range(4), groups)
    ax.set_ylim(0, 108)
    ax.set_ylabel("成功率（%）")
    legend(fig, [ax])
    save(fig, "e0_baseline_suites.png", "基座零样本评测（同步执行）",
         "主底座 lerobot/smolvla_libero，参照 HuggingFaceVLA/smolvla_libero；300 局/组；Wilson 95% 区间。数据 results/E0")


def e4():
    deltas = [0, 2, 4, 8]
    fig, axes = new(2, sharey=True)
    for ax, (suite, label) in zip(axes, SUITES.items()):
        sync = rate(load(f"results/CAL2cpu/sync_id_{suite}"))
        curves = {
            "Skip": [f"results/E4/skip_d0_{suite}", f"results/E4/skip_d2_{suite}",
                     f"results/CAL2cpu/skip_id_{suite}", f"results/E4/skip_d8_{suite}"],
            "NA": [None, f"results/E4/na_d2_{suite}", f"results/CAL2cpu/na_id_{suite}", f"results/E4/na_d8_{suite}"],
            "Ours": [f"results/E4/ours_s*_d0_{suite}", f"results/E4/ours_s*_d2_{suite}",
                     f"results/E3_2cpu/ours_s*_id_{suite}", f"results/E4/ours_s*_d8_{suite}"],
        }
        if sync:
            ax.axhline(sync[0], color=COLOR["Sync"], lw=2, ls="--", label="Sync（无延迟参考）")
        for name, pats in curves.items():
            pts = [(d, rate(load(p))) for d, p in zip(deltas, pats) if p]
            pts = [(d, v) for d, v in pts if v]
            if not pts:
                continue
            ax.errorbar([d for d, _ in pts], [v[0] for _, v in pts],
                        yerr=[[v[1] for _, v in pts], [v[2] for _, v in pts]],
                        color=COLOR[name], lw=2, marker="o", ms=8, capsize=3, label=name)
            for d, v in pts:
                if name == "Ours" and d == 0:
                    off = (8, -16)
                else:
                    off = {"Skip": (6, 6), "Ours": (-30, -16), "NA": (6, 6)}[name]
                ax.annotate(f"{v[0]:.1f}", (d, v[0]), xytext=off, textcoords="offset points", fontsize=11, color=COLOR[name])
        ax.set_xticks(deltas, [f"{d}\n{d * 50} ms" for d in deltas])
        ax.set_xlim(-0.5, 8.9)
        ax.set_title(label, pad=4)
        ax.set_xlabel("注入延迟 Δ（控制步 / 仿真时间）")
        ax.set_ylim(-3, 100)
    fig.subplots_adjust(bottom=0.17)
    axes[0].set_ylabel("成功率（%）")
    legend(fig, axes)
    save(fig, "e4_delta_sweep.png", "注入延迟扫描：成功率随 Δ 的变化",
         "同一台机器（2cpu）配对；init 0–9 × 3 种子 = 300 局/点；Wilson 95% 区间。数据 results/E4、results/CAL2cpu")


def a2():
    fig, axes = new(2, sharey=True)
    series = ["不外推", "加运动学外推(A2)"]
    colors = dict(zip(series, ["#257de0", "#f47230"]))
    for ax, (suite, label) in zip(axes, SUITES.items()):
        data = {("Skip Δ4", series[0]): rate(load(f"results/CAL2cpu/skip_id_{suite}")),
                ("Skip Δ4", series[1]): rate(load(f"results/E5/a2_skip4_{suite}")),
                ("NA Δ4", series[0]): rate(load(f"results/CAL2cpu/na_id_{suite}")),
                ("NA Δ4", series[1]): rate(load(f"results/E5/a2_na4_{suite}"))}
        bars(ax, ["Skip Δ4", "NA Δ4"], series, data, colors, 0.7)
        ax.set_title(label, pad=4)
    axes[0].set_ylabel("成功率（%）")
    legend(fig, axes)
    save(fig, "e5_ablation_a2.png", "消融：请求时刻的末端状态外推（A2）",
         "图像不外推；2cpu 同机配对，300 局/组；Wilson 95% 区间。数据 results/E5、results/CAL2cpu")


def ladder():
    series = ["Skip", "L0 续训", "L1 前缀条件化", "L2 +状态头(Ours)", "A2 运动学外推"]
    colors = dict(zip(series, ["#00b894", "#8d99a6", "#f4a030", "#ec4647", "#257de0"]))
    pats = ["results/CAL2cpu/skip_id_{}", "results/E5/l0_s*_skip4_{}", "results/E5/l1_s*_skip4_{}",
            "results/E3_2cpu/ours_s*_id_{}", "results/E5/a2_skip4_{}"]
    data = {(label, s): rate(load(p.format(suite))) for suite, label in SUITES.items() for s, p in zip(series, pats)}
    fig, ax = new()
    bars(ax, list(SUITES.values()), series, data, colors, 0.86)
    ax.set_ylabel("成功率（%）")
    legend(fig, [ax])
    save(fig, "e5_ladder.png", "归因阶梯：训练分布内成功率（Δ=4）",
         "同机（2cpu）；init 0–9 × 3 种子 = 300 局/组；L0–L2 为 3 个训练种子合并；Wilson 95% 区间。数据 results/E5、E3_2cpu、CAL2cpu")


def fa_curves():
    fig, axes = new(2)
    fig.subplots_adjust(wspace=0.2)
    for mode, color in (("L0", "#8d99a6"), ("L1", "#f4a030"), ("L2", "#ec4647")):
        logs = []
        for seed in (1000, 2000, 3000):
            with open(f"checkpoints/fa_{mode}_s{seed}/train_log.csv", newline="") as h:
                logs.append(list(csv.DictReader(h)))

        def mean(split, key):
            cols = [[(int(x["step"]), float(x[key])) for x in r if x["split"] == split] for r in logs]
            return [c[0][0] for c in zip(*cols)], [sum(v for _, v in c) / len(c) for c in zip(*cols)]

        x, y = mean("train", "flow_loss")
        smooth = [sum(y[max(0, i - 4):i + 1]) / len(y[max(0, i - 4):i + 1]) for i in range(len(y))]
        axes[0].plot(x, smooth, color=color, lw=1.6, label=mode)
        x, y = mean("val", "flow_loss")
        axes[0].plot(x, y, color=color, ls="none", marker="o", ms=8)
        if mode == "L2":
            for split, ls, name in (("train", "-", "训练"), ("val", "--", "验证")):
                x, y = mean(split, "head_loss")
                axes[1].plot(x, y, color=color, ls=ls, lw=1.6, marker="o" if split == "val" else None, label=f"L2 {name}")
    axes[0].set_title("流匹配损失（线=训练，点=验证）", pad=4)
    axes[1].set_title("前瞻状态头损失（归一化 MSE，对数轴）", pad=4)
    axes[1].set_yscale("log")
    axes[1].legend()
    for ax in axes:
        ax.set_xlabel("训练步")
    legend(fig, [axes[0]])
    save(fig, "train_curve_fa.png", "L0 / L1 / L2 训练曲线（3 个训练种子均值）",
         "每 50 步记一个训练批次，训练流损失做 5 点滑动平均；L0 无前缀，损失计算位置与 L1/L2 不同，数值不可直接比较。数据 checkpoints/fa_*/train_log.csv")


def method_runs(method, cond, suite):
    """cond: id / para / pert。SmolVLA 各方法与 Ours 均取 2cpu（同机）；ACT-L 的 ID 只在 lab-wsl 跑过。"""
    if method == "ACT-L":
        return load(f"{'results/E3' if cond == 'id' else 'results/E3_2cpu'}/act_s*_{cond}_{suite}")
    if method == "Ours":
        return load(f"results/E3_2cpu/ours_s*_{cond}_{suite}")
    return load(f"{'results/CAL2cpu' if cond == 'id' else 'results/E3_2cpu'}/{method.lower()}_{cond}_{suite}")


def conditions():
    methods = ["Sync", "NA", "Skip", "ACT-L", "Ours"]
    conds = {"id": "训练分布内", "para": "指令改写(PARA)", "pert": "场景扰动(PERT)"}
    fig, axes = plt.subplots(2, 1, figsize=(12.8, 9.0), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.86, bottom=0.07, hspace=0.18)
    for ax, (suite, label) in zip(axes, SUITES.items()):
        data = {(cl, m): rate(method_runs(m, c, suite)) for c, cl in conds.items() for m in methods}
        bars(ax, list(conds.values()), methods, data, COLOR, 0.86)
        ax.set_title(label, pad=2)
        ax.set_ylabel("成功率（%）")
    legend(fig, axes, 0.945)
    save(fig, "e3_three_conditions.png", "三类测试条件下的成功率（Δ=4）",
         "init 0–9 × 3 种子；Wilson 95% 区间。除 ACT-L 的 ID（lab-wsl）外均为同一台机器（2cpu）。数据 results/CAL2cpu、E3、E3_2cpu")


def per_task():
    methods = ["Sync", "NA", "Skip", "ACT-L", "Ours"]
    markers = {"Sync": "o", "NA": "X", "Skip": "s", "ACT-L": "D", "Ours": "^"}
    fig, axes = new(2, sharey=True)
    for ax, (suite, label) in zip(axes, SUITES.items()):
        for j, m in enumerate(methods):
            rows = method_runs(m, "id", suite)
            xs, ys = [], []
            for t in range(10):
                v = rate([r for r in rows if int(r["task_id"]) == t])
                if v:
                    xs.append(t + (j - 2) * 0.15)
                    ys.append(v[0])
            ax.scatter(xs, ys, s=64, marker=markers[m], color=COLOR[m], label=m, edgecolors="white", linewidths=1)
        ax.set_xticks(range(10), [f"T{t}" for t in range(10)])
        ax.set_title(label, pad=4)
        ax.set_xlabel("任务编号（指令见附录）")
        ax.set_ylim(-4, 104)
    axes[0].set_ylabel("成功率（%）")
    legend(fig, axes)
    save(fig, "e3_per_task.png", "逐任务成功率（训练分布内，Δ=4）",
         "每任务每方法 30 局；ACT-L 为 lab-wsl，其余为 2cpu。数据 results/CAL2cpu、E3、E3_2cpu")


def train_curves():
    fig, axes = new(2)
    fig.subplots_adjust(wspace=0.2)
    for ax, key, label in zip(axes, ["loss", "l1"], ["总损失（L1 + KL 项，对数轴）", "动作 L1 误差（归一化动作空间）"]):
        for seed, color in zip([1000, 2000, 3000], ["#257de0", "#f47230", "#00b894"]):
            with open(f"results/E1/act_lang_s{seed}/train_metrics.csv", newline="") as h:
                r = list(csv.DictReader(h))
            ax.plot([int(x["step"]) for x in r], [float(x[key]) for x in r], color=color, lw=1.4, label=f"种子 {seed}")
        ax.set_title(label, pad=4)
        ax.set_xlabel("训练步")
        if key == "loss":
            ax.set_yscale("log")
    legend(fig, axes)
    save(fig, "train_curve_act_lang.png", "ACT-L（语言条件行为克隆基线）训练曲线",
         "每 100 步记录一次，未平滑。数据 results/E1/act_lang_s*/train_metrics.csv")


def latency():
    # T1d 重测（results/T1/lat_*）：底座 10 步与 Ours 10/5/3 步，同一批 78 回合/配置；
    # 各配置 git_sha 不同（51194a5 / 0fd10f1 / 587101f），L2 推理路径未变。ACT-L 未同批重测，不入本图。
    RUNS = [("lat_main_ns10", "底座\n去噪 10 步"), ("lat_ours_ns10", "Ours\n去噪 10 步"),
            ("lat_ours_ns5", "Ours\n去噪 5 步"), ("lat_ours_ns3", "Ours\n去噪 3 步")]
    runs = [(name, yaml.safe_load(open(f"results/T1/{name}/summary.yaml"))) for name, _ in RUNS]
    labels = [label for _, label in RUNS]
    stages = [("pre", "预处理", "#257de0"), ("vlm", "视觉+语言前缀", "#f47230"),
              ("denoise", "去噪", "#00b894"), ("post", "后处理", "#6a4ce2")]
    fig, ax = new()
    bottom = [0.0] * len(runs)
    for key, name, color in stages:
        h = [s["latency_ms"][key]["mean"] for _, s in runs]
        ax.bar(labels, h, 0.55, bottom=bottom, color=color, label=name, edgecolor="white", linewidth=1.5)
        bottom = [b + v for b, v in zip(bottom, h)]
    for i, (_, s) in enumerate(runs):
        e = s["latency_ms"]["e2e"]
        ax.plot(i, e["p95"], marker="_", ms=34, mew=2.5, color="#222", label="端到端 p95" if i == 0 else None)
        ax.text(i + 0.3, bottom[i], f"均值 {e['mean']:.0f}\np50 {e['p50']:.0f}\np95 {e['p95']:.0f}", va="top", fontsize=11)
    for d, ls in ((4, "--"), (8, ":")):
        ax.axhline(d * 50, color="#555", lw=1.2, ls=ls)
        ax.text(len(runs) - 0.5, d * 50 + 3, f"Δ={d}（{d * 50} ms）", ha="right", fontsize=11, color="#555")
    ax.set_ylim(0, max(440, max(s["latency_ms"]["e2e"]["p95"] for _, s in runs) * 1.15))
    ax.set_ylabel("单次请求延迟（ms）")
    legend(fig, [ax])
    save(fig, "e6_latency.png", "单环境端到端推理延迟分解（RTX 5080）",
         "柱为各阶段均值；batch=1，闭环仿真内测得，非嵌入式平台实测。数据 results/T1/lat_*（T1d 重测）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures")
    OUT = Path(ap.parse_args().out)
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in (e0, e4, a2, ladder, conditions, per_task, train_curves, fa_curves, latency):
        fn()
