"""汇总 E0 与 S1 实测为 1 页 results/latest_snapshot.md（供审稿模型）。数字全部来自 results/**。"""
import csv, json, subprocess
from pathlib import Path
import numpy as np

# arXiv:2611.38676 执行 10 步的数值（plan v3 §0 转录；版本与样本量不同，仅作量级对照）
LIT = {"libero_spatial": 75.4, "libero_10": 70.6, "libero_object": 92.8, "libero_goal": 89.0}
rng = np.random.default_rng(0)

def ci(rows):
    """按任务整簇自助法 95% 区间。"""
    by = {}
    for r in rows:
        by.setdefault(r["task_id"], []).append(int(r["success"]))
    g = [np.array(v) for v in by.values()]
    if len(g) < 2:
        return "—"
    m = [np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))]).mean() * 100 for _ in range(5000)]
    return f"[{np.percentile(m, 2.5):.1f}, {np.percentile(m, 97.5):.1f}]"

sr = lambda rs: f"{100 * np.mean([int(r['success']) for r in rs]):.1f}" if rs else "—"
L = ["# S1 出口快照（自动生成：eval/snapshot_s1.py）", "",
     f"git: {subprocess.run(['git','rev-parse','--short','HEAD'],capture_output=True,text=True).stdout.strip()}", "",
     "## E0 零样本复现（init 0-9，n_envs=10；备选底座沿用自带 n_action_steps=1）",
     "| run | 局数 | 成功率% | 任务簇 95%CI | seed1000 / 2000 / 3000 | 文献量级% | 均步数(成功局) |", "|---|---:|---:|---|---|---:|---:|"]
per_task = []
for p in sorted(Path("results/E0").glob("*/episodes.csv")):
    rows = list(csv.DictReader(open(p)))
    if not rows:
        continue
    suite, name = rows[0]["suite"], p.parent.name
    seeds = " / ".join(sr([r for r in rows if r["seed"] == s]) for s in ("1000", "2000", "3000"))
    ok = [int(r["steps"]) for r in rows if r["success"] == "1"]
    lit = LIT[suite] if name.startswith("main") else "—"
    L.append(f"| {name} | {len(rows)} | {sr(rows)} | {ci(rows)} | {seeds} | {lit} | {np.mean(ok) if ok else 0:.0f} |")
    t = sorted({int(r["task_id"]) for r in rows})
    per_task.append(f"- {name}: " + ", ".join(f"t{i}={sr([r for r in rows if int(r['task_id']) == i])}" for i in t))
    walls = sorted({(r["task_id"], r["seed"], float(r["wall_s"])) for r in rows})
    per_task.append(f"  - 整批墙钟 s：中位 {np.median([w[2] for w in walls]):.0f}，最大 {max(w[2] for w in walls):.0f}，合计 {sum(w[2] for w in walls) / 60:.1f} min")
L += ["", "## 逐任务成功率% 与耗时"] + per_task
L += ["", "## 吞吐与显存实测（results/S1/bench.csv；任务 0，单批；peak_gpu 含约 0.3 GiB 基线占用）", "```",
      Path("results/S1/bench.csv").read_text().strip(), "```"]
L += ["", "## S1 必查（results/S1/checks.json）", "```", json.dumps(json.load(open("results/S1/checks.json")), ensure_ascii=False), "```",
      "- 相机：env 图经 180° 翻转后与 lerobot/libero 的 image/image2 内容、方向一致（results/S1/camera_compare.png）。",
      "- 归一化：底座预/后处理器内的 state/action mean、std 与 lerobot/libero 的 stats.json 一致（打印到 4 位）。",
      "- 控制频率：20 Hz 回放示范动作的位移/动作斜率与数据集吻合（10 Hz 不吻合）→ 数据 1 帧 = 1 控制步；元数据 fps=10 只是标签。",
      "- 初态：0.7.1 向量环境不自动 reset，无“成功后跳初态”；逐局初态号按 LiberoEnv 规则推算（非环境直接读出）。"]
q = lambda d: sorted(x.name for x in Path("queue", d).glob("*.sh"))
L += ["", "## 队列与告警", f"done={q('done')}", f"failed={q('failed')}", "```",
      Path("logs/ALERT.md").read_text().strip() if Path("logs/ALERT.md").exists() else "无告警", "```"]
Path("results/latest_snapshot.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
