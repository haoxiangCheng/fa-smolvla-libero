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
            if l0 > 0 and (l0 - l1) / l0 < RULES["loss_min_rel_drop"] and last < 0.5 * float(os.environ.get("TOTAL_STEPS", 1e9)):
                return f"{job}: loss 停滞（{l0:.4f}->{l1:.4f}）@ {p}"
        ck = list((PROJ / "checkpoints").glob(f"{p.parent.name}/**/*"))
        if ck and time.time() - max(os.path.getmtime(c) for c in ck) > RULES["ckpt_stale_min"] * 60:
            return f"{job}: checkpoint 超 {RULES['ckpt_stale_min']} min 未更新 @ {p.parent.name}"
    # 评测
    for p in newest_runs("results/*/*/episodes.csv", started):
        rows = read_csv(p)
        if len(rows) >= RULES["min_eps_for_sr_check"]:
            sr = sum(int(float(r["success"])) for r in rows) / len(rows)
            bl = p.parent / "baseline.txt"
            if bl.exists() and sr < float(bl.read_text()) - RULES["sr_drop_vs_baseline"]:
                warn(f"{job}: 成功率 {sr:.2f} 低于基线 {bl.read_text().strip()} 超 30pt，请排查程序错误 @ {p}")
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
