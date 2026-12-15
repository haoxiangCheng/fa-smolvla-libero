"""E6 延迟长尾诊断（只诊断，不产出报告指标）：由 latency_bench.py --diag N 调用。

每次推理记录：total=整次墙钟；launch=predict 返回前（命令提交）；sync=之后等 GPU 的时间；cpu=本线程 CPU 时间；
small_ms=1000 个小算子的提交+执行（受提交时延支配）；big_ms=大矩阵乘（受 GPU 算力/时钟支配）。
条件：b2b=连续推理；gap500=每次间隔 0.5 s；render=仿真环境存活且每次推理前步进并渲染一帧。
另用 nvidia-smi 每 200 ms 记时钟/占用。输出 <out>/{diag.csv, gpu.csv}。
"""
import csv, shutil, subprocess, time

import numpy as np, torch


def _sync_ms(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t)


def run(n, out, batch, predict, bank, key, make_env):
    x = torch.zeros(64, device="cuda")
    m = torch.randn(4096, 4096, device="cuda")

    def small():
        for _ in range(1000):
            x.add_(1.0)

    def big():
        for _ in range(4):
            torch.mm(m, m)

    smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    gpu = open(out / "gpu.csv", "w")
    mon = subprocess.Popen([smi, "--query-gpu=timestamp,pstate,clocks.sm,clocks.mem,utilization.gpu,memory.used,power.draw",
                            "--format=csv", "-lms", "200"], stdout=gpu)
    f = open(out / "diag.csv", "w", newline="")
    w = csv.writer(f)
    w.writerow(["cond", "i", "unix_t", "total_ms", "pre_return_ms", "sync_ms", "cpu_ms", "small_ms", "big_ms"])
    bank.start([key])
    try:
        with torch.no_grad():
            for cond in ("b2b", "gap500", "render", "b2b_again"):
                env = None
                if cond == "render":
                    env = make_env()
                    env.reset(seed=[0])
                for i in range(-5, n):
                    if cond == "gap500":
                        time.sleep(0.5)
                    if env is not None:
                        env.step(np.zeros(env.action_space.shape, dtype=np.float32))
                    s_ms, b_ms = _sync_ms(small), _sync_ms(big)
                    bank.set_time(0)
                    torch.cuda.synchronize()
                    stamp, c0, t0 = time.time(), time.thread_time(), time.perf_counter()
                    predict(dict(batch))
                    t1 = time.perf_counter()
                    torch.cuda.synchronize()
                    t2, c1 = time.perf_counter(), time.thread_time()
                    if i >= 0:
                        ms = [1000 * (t2 - t0), 1000 * (t1 - t0), 1000 * (t2 - t1), 1000 * (c1 - c0), s_ms, b_ms]
                        w.writerow([cond, i, round(stamp, 3), *(round(v, 3) for v in ms)])
                if env is not None:
                    env.close()
                f.flush()
                print(f"diag {cond} done", flush=True)
    finally:
        mon.terminate()
        f.close()
        gpu.close()
