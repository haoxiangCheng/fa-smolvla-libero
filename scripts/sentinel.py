"""硬指标哨兵（lab-wsl，0 Token 监控）。
运行：nohup .env/bin/python scripts/sentinel.py > logs/sentinel.log 2>&1 &
约定（训练/评测脚本必须遵守）：
  训练：results/<exp>/<run>/train_metrics.csv，列至少含 step,loss；checkpoint 写到 checkpoints/<run>/
  评测：results/<exp>/<run>/episodes.csv，列至少含 success,steps,wall_s；同目录 baseline.txt 可写基线成功率(0-1)
触发红线 → 写 queue/STOP（原因）+ logs/ALERT.md，并由 queue_run.sh 停止当前任务。
例外：成功率偏低只写 [WARN] 不停队列（负结果须保留）。
阈值集中在 RULES，修改需记入 work/log.md。
"""
import csv, os, subprocess, time, math, glob
from pathlib import Path

PROJ = Path(os.environ.get("PROJ", Path.home() / "projects/vla-hw3"))
RULES = dict(
    loss_window_steps=2000, loss_min_rel_drop=0.01,  # 2k step 内 loss 相对下降 <1%
    ckpt_stale_min=60,                               # checkpoint 超 60 min 未更新（仅训练任务）
    gpu_idle_util=5, gpu_idle_min=10,                # GPU 利用率 <5% 持续 10 min
    sr_drop_vs_baseline=0.30,                        # 成功率低于基线 30pt（疑似协议 bug）
    episode_slow_factor=3.0,                         # 单 episode 耗时 > S1 实测值 ×3
    episode_ref_s=float(os.environ.get("EPISODE_REF_S", "0")),  # S1 实测后填
    min_eps_for_sr_check=20,
)

def alert(reason):
    (PROJ / "queue/STOP").write_text(reason + "\n")
    with open(PROJ / "logs/ALERT.md", "a", encoding="utf-8") as f:
        f.write(f"- {time.strftime('%F %T')} {reason}\n")
    print("ALERT", reason, flush=True)

def warn(reason, _seen=set()):
    """只告警不停队列（用于低成功率：排除程序错误后须保留负结果，plan v3 §6/§9）。"""
    if reason in _seen:
        return
    _seen.add(reason)
    with open(PROJ / "logs/ALERT.md", "a", encoding="utf-8") as f:
        f.write(f"- {time.strftime('%F %T')} [WARN 未停队列] {reason}\n")
    print("WARN", reason, flush=True)

def running_job():
    pids = list((PROJ / "queue/running").glob("*.pid"))
    return pids[0].stem if pids else None

def read_csv(p):
    try:
        with open(p, newline="") as f:
            return list(csv.DictReader(f))
    except FileNotFoundError:
        return []

def gpu_util():
    try:
        out = subprocess.run(["/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None

def newest_runs(pattern, since):
    return [Path(p) for p in glob.glob(str(PROJ / pattern)) if os.path.getmtime(p) >= since]

def expected_tasks(run_dir):
    """从 run 目录的 config.yaml 读 task_ids；读不到返回 None（此时不做基线比较）。"""
    try:
        import yaml
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        return {str(t) for t in cfg["task_ids"]}
    except Exception:
        return None

def total_steps(run_dir):
    """训练总步数：run 目录 config.yaml 的 total_steps；读不到时视为很大（停滞检查全程生效）。"""
    try:
        import yaml
        return float(yaml.safe_load((run_dir / "config.yaml").read_text())["total_steps"])
    except Exception:
        return 1e9

def check(job, started):
    # 训练 loss
    for p in newest_runs("results/*/*/train_metrics.csv", started):
        rows = read_csv(p)
        if not rows:
            continue
        for r in rows[-5:]:
            v = float(r["loss"])
            if math.isnan(v) or math.isinf(v):
                return f"{job}: loss NaN/Inf @ {p}"
        last = int(float(rows[-1]["step"]))
        old = [r for r in rows if int(float(r["step"])) <= last - RULES["loss_window_steps"]]
        if old:
            l0 = sum(float(r["loss"]) for r in old[-20:]) / len(old[-20:])
            l1 = sum(float(r["loss"]) for r in rows[-20:]) / len(rows[-20:])
            if l0 > 0 and (l0 - l1) / l0 < RULES["loss_min_rel_drop"] and last < 0.5 * total_steps(p.parent):
                return f"{job}: loss 停滞（{l0:.4f}->{l1:.4f}）@ {p}"
        ck = list((PROJ / "checkpoints").glob(f"{p.parent.name}/**/*"))
        if ck and time.time() - max(os.path.getmtime(c) for c in ck) > RULES["ckpt_stale_min"] * 60:
            return f"{job}: checkpoint 超 {RULES['ckpt_stale_min']} min 未更新 @ {p.parent.name}"
    # 评测
    for p in newest_runs("results/*/*/episodes.csv", started):
        rows = read_csv(p)
        if len(rows) >= RULES["min_eps_for_sr_check"]:
            # episodes.csv 按任务顺序写入（先 task0 全部，再 task1…），部分结果只代表前几个任务，
            # 不能直接和整套基线比。规则：
            #  1) 早期程序错误检查：已有 ≥min_eps 局且全部失败 → WARN；
            #  2) 基线比较：config.yaml 的 task_ids 每个都已有结果后，按任务等权平均再比。
            n_succ = sum(int(float(r["success"])) for r in rows)
            if n_succ == 0:
                warn(f"{job}: 前 {len(rows)} 局全部失败，疑似程序错误 @ {p}")
            per = {}
            for r in rows:
                per.setdefault(str(r["task_id"]), []).append(int(float(r["success"])))
            expected = expected_tasks(p.parent)
            bl = p.parent / "baseline.txt"
            if bl.exists() and expected and expected <= set(per):
                sr = sum(sum(v) / len(v) for k, v in per.items() if k in expected) / len(expected)
                if sr < float(bl.read_text()) - RULES["sr_drop_vs_baseline"]:
                    warn(f"{job}: 成功率 {sr:.2f}（{len(expected)} 个任务等权，{len(rows)} 局）低于基线 {bl.read_text().strip()} 超 30pt，请排查程序错误 @ {p}")
        if rows and RULES["episode_ref_s"] > 0:
            w = float(rows[-1].get("wall_s", 0) or 0)
            if w > RULES["episode_ref_s"] * RULES["episode_slow_factor"]:
                return f"{job}: 单 episode {w:.0f}s 超参考值 ×3 @ {p}"
    return None

def main():
    idle_since, cur, started = None, None, time.time()
    while True:
        job = running_job()
        if job != cur:
            cur, started, idle_since = job, time.time(), None
        if job:
            u = gpu_util()
            if u is not None and u < RULES["gpu_idle_util"]:
                idle_since = idle_since or time.time()
                if time.time() - idle_since > RULES["gpu_idle_min"] * 60 and "cpu" not in job:
                    alert(f"{job}: GPU 利用率 <{RULES['gpu_idle_util']}% 已 {RULES['gpu_idle_min']} min")
            else:
                idle_since = None
            r = check(job, started)
            if r:
                alert(r)
        time.sleep(60)

if __name__ == "__main__":
    main()
