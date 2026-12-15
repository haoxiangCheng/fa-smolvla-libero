"""评测清单：扫描 results/**/episodes.csv，逐组列出配置、种子与指标原始值，写 results/checklist.md。
配对差值直接附上 results/**/*paired*.txt 原文，E6 延迟取 results/E6/*/summary.yaml。数字全部来自结果文件，回传新结果后重跑即可。
用法（项目根）：python eval/make_checklist.py
"""
import csv
from pathlib import Path

import numpy as np
import yaml

ROOT = Path("results")
GROUPS = [("E0 基座零样本复现", "E0"), ("E1 ACT-L 开发集", "E1"), ("E3 三条件（test）", "E3"), ("E3 PARA/PERT 与学习型方法（2cpu）", "E3_2cpu"),
          ("E4 延迟扫描", "E4"), ("E5 消融", "E5"), ("跨机校准（2cpu）", "CAL2cpu"), ("开发集调参（不作正式结果）", "S2"),
          ("学习型方法开发集闸门（g2_*，不作正式结果）与语言诊断（diag_*）", "S3"), ("分辨率对照", "S1"), ("E6 去噪步数回测（Ours，Δ=4 Skip）", "E6_steps")]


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
           "基座 `lerobot/smolvla_libero@1611e7b`，执行 10 步。逐局原始记录见各目录的 `episodes.csv`。", ""]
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

    out += ["## E1 ACT-L 训练配置", ""]
    rows = []
    for f in sorted((ROOT / "E1").glob("act_lang_s*/config.yaml")):
        c = yaml.safe_load(open(f))
        rows.append([c["run"], str(c["seed"]), str(c["steps"]), str(c["batch_size"]), str(c["lr"]), str(c["chunk_size"]), c["dataset"]])
    out += table(["run", "训练种子", "步数", "batch", "学习率", "chunk", "数据"], rows)

    out += ["## 配对统计原文", ""]
    for f in sorted(ROOT.rglob("*paired*.txt")):
        out += [f"### {f.relative_to(ROOT).as_posix()}", "", "```", f.read_text(encoding="utf-8").rstrip(), "```", ""]

    diag = (sorted((ROOT / "S3").glob("state_head_err.csv")) + sorted((ROOT / "S3").glob("diag_*.csv"))
            + sorted((ROOT / "S3").glob("diag_*.txt")) + sorted((ROOT / "S3").glob("supp_stats.txt")))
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
