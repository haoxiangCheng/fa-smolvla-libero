"""E0/verify 评测入口：逐任务复用 LeRobot 的 rollout()（与 lerobot-eval 同流程），只补逐局记录与断点续跑。
输出 <out>/{config.yaml, episodes.csv, git_sha.txt, videos/}。wall_s 为整批（n_envs 局并行）墙钟时间。
"""
import argparse, csv, os, subprocess, time
from pathlib import Path
import numpy as np, torch, yaml, imageio.v2 as imageio
from huggingface_hub import snapshot_download
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.scripts.lerobot_eval import rollout
from lerobot.utils.random_utils import set_seed


def main():
    P = yaml.safe_load(open("configs/eval_protocol.yaml"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="main", choices=["main", "reference"])
    ap.add_argument("--suite", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=P["seeds"])
    ap.add_argument("--task-ids", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--episodes-per-task", type=int, default=10)
    ap.add_argument("--n-envs", type=int, default=P["env"]["n_envs"])
    ap.add_argument("--video", type=int, default=1, help="每任务首个种子首批保存前几个环境的视频")
    ap.add_argument("--out", required=True)
    ap.add_argument("--obs-size", type=int, default=P["env"]["obs_size"], help="仿真渲染边长；仅对照实验覆盖协议值")
    a = ap.parse_args()
    assert a.episodes_per_task % a.n_envs == 0, "episodes-per-task 必须是 n-envs 的整数倍"
    out = Path(a.out); (out / "videos").mkdir(parents=True, exist_ok=True)
    pc = P["policy"][a.policy]
    path = snapshot_download(pc["repo"], revision=pc.get("revision"), local_files_only=True)
    rename = pc["rename_map"]
    torch.backends.cudnn.benchmark = True
    set_seed(a.seeds[0])

    def env_cfg(tid):
        s = a.obs_size
        return LiberoEnvConfig(task=a.suite, task_ids=[tid], observation_height=s, observation_width=s)

    pcfg = PreTrainedConfig.from_pretrained(path); pcfg.pretrained_path = path; pcfg.device = "cuda"
    ecfg = env_cfg(a.task_ids[0])
    policy = make_policy(cfg=pcfg, env_cfg=ecfg, rename_map=rename); policy.eval()
    pre, post = make_pre_post_processors(policy_cfg=pcfg, pretrained_path=path, preprocessor_overrides={
        "device_processor": {"device": "cuda"}, "rename_observations_processor": {"rename_map": rename}})
    env_pre, env_post = make_env_pre_post_processors(env_cfg=ecfg, policy_cfg=pcfg)

    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (out / "git_sha.txt").write_text(sha + "\n")
    (out / "config.yaml").write_text(yaml.safe_dump(dict(vars(a), policy_path=path, n_action_steps=pcfg.n_action_steps,
                                                         protocol=P["version"]), allow_unicode=True))
    csv_path = out / "episodes.csv"
    cols = ["suite", "task_id", "task", "init_state", "seed", "success", "steps", "wall_s", "n_envs", "policy"]
    done_keys = set()
    if csv_path.exists():
        done_keys = {(int(r["task_id"]), int(r["seed"]), int(r["init_state"])) for r in csv.DictReader(open(csv_path))}
    else:
        csv.writer(open(csv_path, "w", newline="")).writerow(cols)

    n_batches = a.episodes_per_task // a.n_envs
    for tid in a.task_ids:
        todo = [(s, b) for s in a.seeds for b in range(n_batches) if (tid, s, b * a.n_envs) not in done_keys]
        if not todo:
            continue
        for seed in sorted({s for s, _ in todo}):
            # 每个种子重建环境，使初态号从 0 开始（LiberoEnv 每次 reset 自增 n_envs）
            t_env = time.time()
            env = make_env(env_cfg(tid), n_envs=a.n_envs, use_async_envs=a.n_envs > 1)[a.suite][tid]
            set_seed(seed)
            try:
                for b in range(n_batches):
                    frames = []
                    cb = None
                    if a.video and b == 0 and seed == a.seeds[0]:
                        cb = lambda e: frames.append(np.stack(e.call("render")[: a.video]))
                    t0 = time.time()
                    with torch.no_grad():
                        r = rollout(env, policy, env_pre, env_post, pre, post,
                                    seeds=list(range(seed + b * a.n_envs, seed + (b + 1) * a.n_envs)), render_callback=cb)
                    wall = time.time() - t0
                    # 向量环境不暴露 init_state_id；按 LiberoEnv 规则推算：episode_index=i，每次 reset 自增 n_envs，对 50 取模
                    init = [(i + b * a.n_envs) % 50 for i in range(a.n_envs)]
                    task = env.call("task_description")[0]
                    done_idx = torch.argmax(r["done"].to(int), dim=1)
                    with open(csv_path, "a", newline="") as f:
                        w = csv.writer(f)
                        for i in range(a.n_envs):
                            n = int(done_idx[i]) + 1
                            ok = int(bool(r["success"][i, :n].any()))
                            w.writerow([a.suite, tid, task, init[i], seed, ok, n, round(wall, 1), a.n_envs, a.policy])
                            if cb and i < a.video:
                                imageio.mimsave(out / "videos" / f"{a.suite}_t{tid}_i{init[i]}_s{seed}_{'ok' if ok else 'fail'}.mp4",
                                                [fr[i] for fr in frames[: n + 1]], fps=P["env"]["control_freq_hz"])
                    vram = torch.cuda.max_memory_allocated() / 2**20
                    print(f"{a.suite} task={tid} seed={seed} batch={b} sr={int(r['success'].any(1).sum())}/{a.n_envs} "
                          f"wall={wall:.1f}s env+wall={time.time()-t_env:.1f}s torch_peak={vram:.0f}MiB", flush=True)
            finally:
                env.close()


if __name__ == "__main__":   # forkserver 子进程会重新导入本文件，入口保护必须保留
    main()
