"""E6 部署效率：单环境 batch=1 的端到端延迟与分阶段计时（Skip 时序，输入链路与 eval/run_eval.py 相同）。

端到端 = env.reset/step 返回（拿到观测）到下一次 env.step 调用（交出动作）之间的墙钟时间，只统计发请求的控制步。
分阶段：pre = 观测到 predict_action_chunk 入口；vlm = 入口到首个 denoise_step（视觉塔 + 语言前缀 KV，含噪声采样）；
denoise = 首个 denoise_step 到返回；post = 返回到 env.step。各边界做 cuda.synchronize。
ACT 无去噪循环：整个前向记在 vlm 列、denoise=0。
用法（项目根）：python policy_server/latency_bench.py --out results/E6/main_ns10 [--num-steps 5] [--policy act|fa --ckpt ...]
另报 replay_infer_ms：脱离仿真连续调用 predict_action_chunk 的对照值（不含前后处理）。
输出 <out>/{requests.csv, summary.yaml}。
"""
import argparse, csv, subprocess, sys, time
from pathlib import Path

import numpy as np, torch, yaml

sys.path.insert(0, "eval")
from huggingface_hub import snapshot_download
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.scripts.lerobot_eval import rollout
from lerobot.utils.random_utils import set_seed

from async_executor import AsyncExecutor
from envpatch import pinned_init_states
from noise import NoiseBank
from run_eval import _Plain

STAGES = ("e2e_ms", "pre_ms", "vlm_ms", "denoise_ms", "post_ms")


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


class Probe:
    def __init__(self):
        self.t0, self.marks, self.rows, self.steps, self.tag, self.last = None, {}, [], 0, None, None

    def wrap_policy(self, policy):
        predict = policy.predict_action_chunk

        def timed_predict(*a, **kw):
            self.last = (dict(a[0]), predict)
            self.marks["in"] = now()
            out = predict(*a, **kw)
            self.marks["out"] = now()
            return out

        policy.predict_action_chunk = timed_predict
        model = getattr(policy, "model", None)
        if hasattr(model, "denoise_step"):
            step = model.denoise_step

            def timed_step(*a, **kw):
                if "dn" not in self.marks:
                    self.marks["dn"] = now()
                return step(*a, **kw)

            model.denoise_step = timed_step

    def wrap_env(self, env):
        step, reset = env.step, env.reset

        def timed_reset(*a, **kw):
            out = reset(*a, **kw)
            self.marks, self.steps, self.t0 = {}, 0, now()
            return out

        def timed_step(action):
            end = now()
            m = self.marks
            if "in" in m:
                dn = m.get("dn", m["out"])
                ms = [1000 * x for x in (end - self.t0, m["in"] - self.t0, dn - m["in"], m["out"] - dn, end - m["out"])]
                self.rows.append([*self.tag, self.steps, *(round(x, 3) for x in ms)])
            out = step(action)
            self.marks, self.steps, self.t0 = {}, self.steps + 1, now()
            return out

        env.step, env.reset = timed_step, timed_reset


def main():
    P = yaml.safe_load(open("configs/eval_protocol.yaml"))
    A = P["async"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="main", choices=["main", "act", "fa"])
    ap.add_argument("--ckpt")
    ap.add_argument("--num-steps", type=int, help="流匹配去噪步数；默认用协议值")
    ap.add_argument("--suites", nargs="+", default=list(P["suites"].values()))
    ap.add_argument("--task-ids", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--delta", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", help="轮换的种子（默认只用协议第一个种子）")
    ap.add_argument("--inits", type=int, nargs="+", default=[0], help="轮换的初态号（默认只用 0）")
    ap.add_argument("--cold-n", type=int, default=20, help="全程前多少次请求记为冷启动，与稳态分开统计")
    ap.add_argument("--boot", type=int, default=1000, help="按回合整体重抽的自助次数")
    ap.add_argument("--warmup", type=int, default=5, help="丢弃的前若干次请求")
    ap.add_argument("--replay", type=int, default=100, help="对照：连续推理次数")
    ap.add_argument("--diag", type=int, default=0, help="长尾诊断：每个条件的推理次数（见 latency_diag.py）")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert (a.policy in ("act", "fa")) == bool(a.ckpt), "--ckpt 与 --policy act/fa 配套"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    gpu_before = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader"],
                                capture_output=True, text=True).stdout.strip()
    torch.backends.cudnn.benchmark = True
    seeds = a.seeds or [P["seeds"][0]]
    seed = seeds[0]
    set_seed(seed)
    obs = 256 if a.policy == "act" else P["env"]["obs_size"]

    def env_cfg(suite, tid):
        return LiberoEnvConfig(task=suite, task_ids=[tid], observation_height=obs, observation_width=obs,
                               fps=P["env"]["control_freq_hz"], control_mode=P["env"]["control_mode"])

    ecfg = env_cfg(a.suites[0], a.task_ids[0])
    if a.policy == "act":
        sys.path.insert(0, "train")
        from act_lang import load_for_eval
        policy, pre_f, post_f = load_for_eval(a.ckpt)
        pre, post, pcfg = _Plain(pre_f), _Plain(post_f), policy.config
        k, num_steps = A["k"], None
    else:
        pc = P["policy"]["main"]
        path = snapshot_download(pc["repo"], revision=pc["revision"], local_files_only=True)
        pcfg = PreTrainedConfig.from_pretrained(path); pcfg.pretrained_path = path; pcfg.device = "cuda"
        if a.num_steps:
            pcfg.num_steps = a.num_steps
        policy = make_policy(cfg=pcfg, env_cfg=ecfg, rename_map=pc["rename_map"]); policy.eval()
        pre, post = make_pre_post_processors(policy_cfg=pcfg, pretrained_path=path, preprocessor_overrides={
            "device_processor": {"device": "cuda"}, "rename_observations_processor": {"rename_map": pc["rename_map"]}})
        if a.policy == "fa":
            sys.path.insert(0, "train")
            import fa_smolvla
            fa_smolvla.load_ckpt(policy, a.ckpt); policy.eval()
        k, num_steps = pcfg.n_action_steps, pcfg.num_steps
        assert policy.model.config.num_steps == num_steps
        assert policy.config.num_steps == num_steps
    env_pre, env_post = make_env_pre_post_processors(env_cfg=ecfg, policy_cfg=pcfg)
    probe = Probe()
    bank = NoiseBank(policy, stride=k)
    probe.wrap_policy(policy)
    agent = AsyncExecutor(policy, "skip", a.delta, k, A["H"], bank)
    if a.policy == "fa":
        fa_smolvla.bind_executor(policy, agent)

    total_steps = total_requests = 0
    for sd in seeds:
      for init in a.inits:
        for suite in a.suites:
          for tid in a.task_ids:
            with pinned_init_states([init], P["env"]["control_freq_hz"], P["env"]["num_steps_wait"]):
                env = make_env(env_cfg(suite, tid), n_envs=1, use_async_envs=False)[suite][tid]
            try:
                probe.tag = (suite, tid, init, sd)
                probe.wrap_env(env)
                bank.start([(suite, tid, init, sd)])
                n_before = len(probe.rows)
                with torch.no_grad():
                    r = rollout(env, agent, env_pre, env_post, pre, post, seeds=[sd])
                n = int(torch.argmax(r["done"].to(int), dim=1)[0]) + 1
                total_steps += n
                total_requests += len(probe.rows) - n_before
                print(f"{suite} task={tid} init={init} seed={sd} steps={n} requests={len(probe.rows) - n_before}", flush=True)
            finally:
                env.close()

    # 对照：脱离仿真、同一输入连续推理（无渲染争用、GPU 不空闲降频），用来区分闭环尾延迟的来源
    batch, raw_predict = probe.last
    bank.start([(a.suites[-1], a.task_ids[-1], a.inits[-1], seeds[-1])])
    replay = []
    with torch.no_grad():
        for _ in range(a.warmup + a.replay):
            bank.set_time(0)
            t0 = now()
            raw_predict(dict(batch))
            replay.append(1000 * (now() - t0))
    replay = np.array(replay[a.warmup:])

    if a.diag:
        import latency_diag
        latency_diag.run(a.diag, out, batch, raw_predict, bank, (a.suites[-1], a.task_ids[-1], 0, seed),
                         lambda: make_env(env_cfg(a.suites[-1], a.task_ids[-1]), n_envs=1,
                                          use_async_envs=False)[a.suites[-1]][a.task_ids[-1]])

    with open(out / "requests.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["suite", "task_id", "init", "seed", "t", *STAGES])
        w.writerows(probe.rows)
    x = np.array([row[5:] for row in probe.rows[a.warmup:]])
    e2e = x[:, 0]
    # 冷启动（全程前 cold_n 次请求）与稳态分开；按回合（suite,task,init,seed）整体重抽做自助区间
    allx = np.array([row[5:] for row in probe.rows]); keys = [tuple(row[:4]) for row in probe.rows]
    cold, steady = allx[:a.cold_n], allx[a.cold_n:]
    ep_ids = sorted(set(keys)); idx = {k: [i for i, kk in enumerate(keys) if kk == k and i >= a.cold_n] for k in ep_ids}
    ep_ids = [k for k in ep_ids if idx[k]]
    rng = np.random.default_rng(0)
    boots = {50: [], 95: []}
    for _ in range(a.boot):
        pick = rng.integers(0, len(ep_ids), len(ep_ids))
        v = allx[np.concatenate([idx[ep_ids[j]] for j in pick]), 0]
        for q in boots: boots[q].append(np.percentile(v, q))
    split = dict(cold_n=len(cold), steady_n=len(steady), n_episodes=len(ep_ids),
                 cold_e2e_ms={"p50": round(float(np.percentile(cold[:, 0], 50)), 2), "p95": round(float(np.percentile(cold[:, 0], 95)), 2), "mean": round(float(cold[:, 0].mean()), 2)},
                 steady_e2e_ms={f"p{q}": round(float(np.percentile(steady[:, 0], q)), 2) for q in (50, 95)}
                                | {f"p{q}_ci95": [round(float(np.percentile(boots[q], 2.5)), 2), round(float(np.percentile(boots[q], 97.5)), 2)] for q in boots},
                 steady_overrun={f"delta{d}": round(float((steady[:, 0] > d * 1000 / P["env"]["control_freq_hz"]).mean()), 4) for d in A["delta_steps"] if d}) if len(steady) and len(ep_ids) else None
    dt = 1000 / P["env"]["control_freq_hz"]
    summary = dict(
        policy=a.policy, ckpt=a.ckpt, num_steps=num_steps, delta=a.delta, k=k, n_requests=len(x), warmup_dropped=a.warmup,
        latency_ms={s[:-3]: {"p50": round(float(np.percentile(x[:, i], 50)), 2), "p95": round(float(np.percentile(x[:, i], 95)), 2),
                             "mean": round(float(x[:, i].mean()), 2)} for i, s in enumerate(STAGES)},
        replay_infer_ms={"p50": round(float(np.percentile(replay, 50)), 2), "p95": round(float(np.percentile(replay, 95)), 2), "n": len(replay)},
        vlm_calls_per_100_steps=round(100 * total_requests / total_steps, 3),
        overrun_rate={f"delta{d}_{int(d * dt)}ms": round(float((e2e > d * dt).mean()), 4) for d in A["delta_steps"] if d}
                     | {f"chunk_k{k}_{int(k * dt)}ms": round(float((e2e > k * dt).mean()), 4)},
        cold_steady=split, seeds=seeds, inits=a.inits,
        gpu_before=gpu_before, torch_peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
        git_sha=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
    )
    (out / "summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False, allow_unicode=True))
    print(yaml.safe_dump(summary, sort_keys=False, allow_unicode=True))


if __name__ == "__main__":
    main()
