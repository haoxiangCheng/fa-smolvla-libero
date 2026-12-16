"""评测清单：扫描 results/**/episodes.csv，逐组列出配置、种子与指标原始值，写 results/checklist.md。
配对差值直接附上 results/**/*paired*.txt 原文，E6 延迟取 results/E6/*/summary.yaml。
v2（protocol-v2）：Stage B/C dev 在 results/T2，Stage E test 在 results/E，训练日志在 checkpoints/D/*/train_log.csv，
配对与 Holm 判定原文取 results/E/agg_E.txt（eval/agg_E.py 生成），v2 平滑度取 results/E/supp_E.txt（eval/supp_E.py 生成）。T1 诊断在 results/T1（T1d 计时取 lat_*/summary.yaml）。
v2 结果与 L2a 训练日志由 2cpu 经本机中转到 lab-wsl（不含 videos/actions/权重），目录内 host.txt 标明原机器。数字全部来自结果文件，回传新结果后重跑即可。
用法（项目根）：python eval/make_checklist.py
"""
import csv
from pathlib import Path

import numpy as np
import yaml

ROOT = Path("results")
GROUPS = [("E0 基座零样本复现", "E0"), ("E1 ACT-L 开发集", "E1"), ("E3 三条件（test）", "E3"), ("E3 PARA/PERT 与学习型方法（2cpu）", "E3_2cpu"),
          ("E4 延迟扫描", "E4"), ("E5 消融", "E5"), ("跨机校准（2cpu）", "CAL2cpu"), ("开发集调参（不作正式结果）", "S2"),
          ("学习型方法开发集闸门（g2_*，不作正式结果）与语言诊断（diag_*）", "S3"), ("分辨率对照", "S1"), ("E6 去噪步数回测（Ours，Δ=4 Skip）", "E6_steps"),
          ("T1 诊断（v1 之后补做，不改主结论）：T1a 分辨率对齐（*256_id）、T1b 改写拆解（para_*）、T1c 部署输入状态误差（state_L2_*）", "T1"),
          ("v2 Stage B/C 开发集（protocol-v2 冻结前选配方与结构；dev 初态 30–49，不作正式结果）", "T2"),
          ("v2 Stage E test（protocol-v2）：main_* 主比较族 Δ4/Δ8（初态 0–29×种子 1000–5000），ladder_* 阶梯（探索性）", "E")]


def span(xs):
    xs = sorted(set(xs))
    return f"{xs[0]}-{xs[-1]}" if len(xs) > 1 and xs == list(range(xs[0], xs[-1] + 1)) else ",".join(map(str, xs))


def mean(rows, key):
    v = [float(r[key]) for r in rows if r.get(key)]
    return f"{np.mean(v):.4f}" if v else "—"


def run_row(d):
    with open(d / "episodes.csv", newline="") as h:
        rows = list(csv.DictReader(h))
    if not rows:
        return None
    cfg = yaml.safe_load(open(d / "config.yaml")) if (d / "config.yaml").exists() else {}
    r0 = rows[0]
    method = r0.get("method") or "native"
    cond = "pert" if r0.get("perturbation") else ("para" if r0.get("instruction") else "id")
    seeds = sorted({int(r["seed"]) for r in rows})
    per_seed = "/".join(f"{100 * np.mean([int(r['success']) for r in rows if int(r['seed']) == s]):.1f}" for s in seeds)
    ok = [float(r["steps"]) for r in rows if int(r["success"])]
    total = sum(float(r["steps"]) for r in rows)
    calls = f"{100 * sum(float(r['requests']) for r in rows) / total:.2f}" if r0.get("requests") else "—"
    host = "2cpu" if (d / "host.txt").exists() else "lab-wsl"
    return [str(d.relative_to(ROOT)).replace("\\", "/"), r0["policy"], method, r0.get("delta") or "—", cond,
            span([r["suite"] for r in rows]) if len({r["suite"] for r in rows}) == 1 else "多套件",
            str(cfg.get("obs_size", "—")), span([int(r["init_state"]) for r in rows]), ",".join(map(str, seeds)),
            str(len(rows)), f"{100 * np.mean([int(r['success']) for r in rows]):.1f}", per_seed,
            f"{np.mean(ok):.1f}" if ok else "—", mean(rows, "d2a"), calls, host]


def table(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows] + [""]


def main():
    head = ["结果目录", "策略", "方法", "Δ", "条件", "套件", "渲染边长", "初态", "评测种子", "局数", "成功率%", "逐种子%",
            "成功局步数", "‖Δ²a‖", "每百步VLM调用", "机器"]
    out = ["# 评测清单", "",
           "由 `eval/make_checklist.py` 从 `results/**/episodes.csv` 生成。协议 `configs/eval_protocol.yaml`（git tag `protocol-v1`），"
           "基座 `lerobot/smolvla_libero@1611e7b`，执行 10 步。逐局原始记录见各目录的 `episodes.csv`。"
           "v2 探索性复验各节（T2、E、v2 训练、v2 统计原文）按 `configs/eval_protocol_v2.yaml`（git tag `protocol-v2`）。", ""]
    for title, sub in GROUPS:
        rows = [run_row(p.parent) for p in sorted((ROOT / sub).rglob("episodes.csv"))]
        rows = [r for r in rows if r]
        if rows:
            out += [f"## {title}", ""] + table(head, rows)

    lat = [f for f in sorted((ROOT / "E6").glob("*/summary.yaml")) if f.parent.name in {"act_s1000", "main_ns10_r3", "ours_ns10_r2", "ours_ns5_r2", "ours_ns3_r2"}]  # 其余批次作废
    if lat:
        rows = []
        for f in lat:
            s = yaml.safe_load(open(f))
            e, o = s["latency_ms"]["e2e"], s["overrun_rate"]
            rows.append([f.parent.name, s["policy"], str(s["num_steps"] or "—"), str(s["n_requests"]), f"{e['p50']:.0f}", f"{e['p95']:.0f}",
                         f"{100 * o['delta4_200ms']:.1f}", f"{100 * o['chunk_k10_500ms']:.1f}", str(s["torch_peak_mib"]), s["gpu_before"]])
        out += ["## E6 单环境延迟", ""] + table(["配置", "策略", "去噪步数", "请求数", "p50/ms", "p95/ms", ">200ms %", ">500ms %",
                                               "显存峰值MiB", "测前GPU"], rows)

    lat1 = sorted((ROOT / "T1").glob("lat_*/summary.yaml"))
    if lat1:
        rows = []
        for f in lat1:
            s = yaml.safe_load(open(f)); cs = s["cold_steady"]; st = cs["steady_e2e_ms"]
            rows.append([f.parent.name, s["policy"], str(s["num_steps"]), str(s["n_requests"]), ",".join(map(str, s["seeds"])),
                         ",".join(map(str, s["inits"])), f"{cs['cold_e2e_ms']['p50']:.0f}", f"{st['p50']:.0f} [{st['p50_ci95'][0]:.0f}, {st['p50_ci95'][1]:.0f}]",
                         f"{st['p95']:.0f} [{st['p95_ci95'][0]:.0f}, {st['p95_ci95'][1]:.0f}]", f"{100 * cs['steady_overrun']['delta4']:.1f}",
                         str(s["torch_peak_mib"]), s["gpu_before"]])
        out += ["## T1d 单环境延迟（独占 GPU，冷启动前 20 次请求与稳态分开）", ""] + table(
            ["配置", "策略", "去噪步数", "请求数", "种子", "初态", "冷启动p50/ms", "稳态p50/ms [95%]", "稳态p95/ms [95%]",
             "稳态>200ms %", "显存峰值MiB", "测前GPU"], rows)

    tl = sorted(Path("checkpoints/D").glob("*/train_log.csv"))
    if tl:
        rows = []
        for f in tl:
            with open(f, newline="") as h:
                lr = list(csv.DictReader(h))
            val = [r for r in lr if r.get("split") == "val"]
            run = f.parent.name
            rows.append([f"checkpoints/D/{run}", run.split("_")[0], run.split("_s")[-1], lr[-1]["step"],
                         f"{float(val[0]['flow7']):.5f}" if val else "—", f"{float(val[-1]['flow7']):.5f}" if val else "—",
                         f"{float(lr[-1]['sec']) / 60:.0f}", "2cpu" if (f.parent / "host.txt").exists() else "lab-wsl"])
        out += ["## v2 训练 run（Stage D，protocol-v2 配方）", "",
                "公共配方：`train/train_fa_smolvla.py --bs 32 --warmup 200 --val-det --head-mask --workers 8 --lr 5e-6 --new-lr 1e-3 "
                "--loss-dims 32 --steps 2000`；L2a 即 `--mode L2`（结构同 v1 的 L2）。val flow7 = 验证集 7 个有效动作维的流损失；用时取日志末行 sec，随同机并行任务数变化，不可横比。", ""]
        out += table(["run", "模式", "训练种子", "步数", "首次val flow7", "末次val flow7", "用时/min", "机器"], rows)

    out += ["## E1 ACT-L 训练配置", ""]
    rows = []
    for f in sorted((ROOT / "E1").glob("act_lang_s*/config.yaml")):
        c = yaml.safe_load(open(f))
        rows.append([c["run"], str(c["seed"]), str(c["steps"]), str(c["batch_size"]), str(c["lr"]), str(c["chunk_size"]), c["dataset"]])
    out += table(["run", "训练种子", "步数", "batch", "学习率", "chunk", "数据"], rows)

    out += ["## 配对统计原文", ""]
    for f in sorted(ROOT.rglob("*paired*.txt")) + sorted((ROOT / "E").glob("agg_E.txt")) + sorted((ROOT / "E").glob("supp_E.txt")) + sorted((ROOT / "T1").glob("t1ab_stats.txt")):
        out += [f"### {f.relative_to(ROOT).as_posix()}", "", "```", f.read_text(encoding="utf-8").rstrip(), "```", ""]

    diag = (sorted((ROOT / "S3").glob("state_head_err.csv")) + sorted((ROOT / "S3").glob("diag_*.csv"))
            + sorted((ROOT / "S3").glob("diag_*.txt")) + sorted((ROOT / "S3").glob("supp_stats.txt"))
            + sorted((ROOT / "T1").glob("t1c_state_err.txt")) + sorted((ROOT / "T2").glob("C_state_head_err.csv")))
    if diag:
        out += ["## 诊断结果（不进正式结果）", "",
                "以下小节是排查用诊断原始输出（状态头误差、填充/状态头/语言诊断、补充统计），不作为正式评测结果，不进报告结果表。", ""]
        for f in diag:
            out += [f"### {f.relative_to(ROOT).as_posix()}", "", "（诊断结果，不进正式结果）", "",
                    "```", f.read_text(encoding="utf-8").rstrip(), "```", ""]
    (ROOT / "checklist.md").write_text("\n".join(out), encoding="utf-8")
    print(f"写入 results/checklist.md，{len(out)} 行")


if __name__ == "__main__":
    main()
