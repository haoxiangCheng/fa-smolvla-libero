"""E0/verify 评测入口：逐任务复用 LeRobot 的 rollout()（与 lerobot-eval 同流程），只补逐局记录与断点续跑。
--method native 为 LeRobot 默认动作队列（E0）；sync/na/skip 走 async_executor 的 M-A 时序。
--policy act --ckpt 评测 ACT-L（须 --obs-size 256）；--extrap 为 A2 运动学外推；
--instruction para / --perturb 为 PARA / PERT 条件（--split 选 dev 或 test 的模板与扰动种子）。
逐批动作（环境动作空间）另存 <out>/actions/*.npz，供后续指标复算。
输出 <out>/{config.yaml, episodes.csv, git_sha.txt, videos/}。wall_s 为整批（n_envs 局并行）墙钟时间。
"""
import argparse, csv, faulthandler, os, subprocess, sys, time
from pathlib import Path
import numpy as np, torch, yaml, imageio.v2 as imageio
from huggingface_hub import snapshot_download
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.scripts.lerobot_eval import rollout
from lerobot.utils.random_utils import set_seed

import perturb

from async_executor import METHODS, AsyncExecutor
from envpatch import pinned_init_states
from kin_extrap import ExtrapPre
from noise import NoiseBank

PARA_KINDS = ("syn", "order", "distract")


class _Plain:
    """把函数包成 rollout() 需要的 processor（有 reset）。"""
    steps = ()

    def __init__(self, f):
        self.f = f

    def __call__(self, x):
        return self.f(x)

    def reset(self):
        pass


def main():
    P = yaml.safe_load(open("configs/eval_protocol.yaml"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="main", choices=["main", "reference", "act", "fa"])
    ap.add_argument("--suite", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=P["seeds"])
    ap.add_argument("--task-ids", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--episodes-per-task", type=int, default=10)
    ap.add_argument("--n-envs", type=int, default=P["env"]["n_envs"])
    ap.add_argument("--video", type=int, default=1, help="每任务首个种子首批保存前几个环境的视频")
    ap.add_argument("--out", required=True)
    ap.add_argument("--obs-size", type=int, default=P["env"]["obs_size"], help="仿真渲染边长；仅对照实验覆盖协议值")
    ap.add_argument("--init-start", type=int, default=0, help="每任务首个初态号（dev/test 划分见协议）")
    ap.add_argument("--n-action-steps", type=int, default=None, help="覆盖协议的执行步数，仅对照实验用（如 h=50）")
    ap.add_argument("--num-steps", type=int, default=None, help="覆盖流匹配去噪步数，仅 E6 回测用（main/fa）")
    ap.add_argument("--method", default="native", choices=["native", *METHODS])
    ap.add_argument("--delta", type=int, default=0, help="控制步延迟 Δ，仅 na/skip")
    ap.add_argument("--ckpt", help="仅 --policy act/fa")
    ap.add_argument("--extrap", action="store_true", help="A2：请求时刻按在途动作外推状态（na/skip）")
    ap.add_argument("--instruction", default="id", choices=["id", "para"])
    ap.add_argument("--perturb", action="store_true")
    ap.add_argument("--split", choices=["dev", "test"], help="PARA/PERT 的模板与种子划分")
    ap.add_argument("--para-file", help="仅诊断用：替换改写指令表（如换成别的任务的指令）")
    ap.add_argument("--log-state", action="store_true", help="T1c：只读记录每步状态与 ŝ，存 states/；不改动作、不耗随机数")
    a = ap.parse_args()
    assert (a.policy in ("act", "fa")) == bool(a.ckpt), "--ckpt 与 --policy act/fa 配套"
    assert not a.log_state or (a.policy == "fa" and a.method == "skip"), "--log-state 只用于 fa+skip"
    assert a.policy != "fa" or a.method == "skip", "S3 学习型方法块从请求时刻起算，按 Skip 时序部署（Δ=0 即同步）"
    assert not a.extrap or (a.method in ("na", "skip") and a.delta > 0 and a.policy == "main")
    if a.instruction == "para" or a.perturb:
        assert a.split, "PARA/PERT 须指定 --split"
        lo, hi = (30, 50) if a.split == "dev" else (0, 20)
        assert lo <= a.init_start and a.init_start + a.episodes_per_task <= hi, "初态号与 --split 不符"
    assert a.method in ("na", "skip") or a.delta == 0, "Δ 只用于 na/skip"
    assert a.method == "native" or (a.policy != "reference" and a.n_action_steps is None), "M-A 只用主底座/ACT 和协议 k"
    assert a.policy != "act" or a.method != "native", "ACT-L 走 M-A 时序"
    assert a.init_start + a.episodes_per_task <= P["init_states"]["per_task_available"], "初态号超出 0-49"
    assert a.episodes_per_task % a.n_envs == 0, "episodes-per-task 必须是 n-envs 的整数倍"
    out = Path(a.out); (out / "videos").mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    set_seed(a.seeds[0])

    def env_cfg(tid):
        s = a.obs_size
        return LiberoEnvConfig(task=a.suite, task_ids=[tid], observation_height=s, observation_width=s,
                               fps=P["env"]["control_freq_hz"], control_mode=P["env"]["control_mode"])

    ecfg = env_cfg(a.task_ids[0])
    if a.policy == "act":
        sys.path.insert(0, "train")
        from act_lang import load_for_eval
        train_seed = torch.load(a.ckpt, map_location="cpu", weights_only=False)["seed"]
        assert a.seeds == [train_seed], f"训练种子 {train_seed} 与评测种子一一配对"
        policy, pre_f, post_f = load_for_eval(a.ckpt)
        pre, post = _Plain(pre_f), _Plain(post_f)
        pcfg, path = policy.config, a.ckpt
    else:
        pc = P["policy"]["main" if a.policy == "fa" else a.policy]
        path = snapshot_download(pc["repo"], revision=pc.get("revision"), local_files_only=True)
        rename = pc["rename_map"]
        pcfg = PreTrainedConfig.from_pretrained(path); pcfg.pretrained_path = path; pcfg.device = "cuda"
        if a.policy in ("main", "fa"):   # 协议里写明的字段必须与 checkpoint 配置一致，不静默依赖默认值
            for k in ("n_action_steps", "chunk_size", "num_steps"):
                assert getattr(pcfg, k) == pc[k], f"{k}: checkpoint={getattr(pcfg, k)} 协议={pc[k]}"
        if a.num_steps is not None:
            assert a.policy in ("main", "fa"), "--num-steps 只用于流匹配底座"
            pcfg.num_steps = a.num_steps
        if a.n_action_steps is not None:
            pcfg.n_action_steps = a.n_action_steps
        policy = make_policy(cfg=pcfg, env_cfg=ecfg, rename_map=rename); policy.eval()
        if a.policy == "fa":   # S3：在底座上挂 L0/L1/L2 补丁并载入训练参数（train/fa_smolvla.py）
            sys.path.insert(0, "train")
            import fa_smolvla
            ck = fa_smolvla.load_ckpt(policy, a.ckpt); policy.eval()
            assert a.seeds == [ck["seed"]], f"训练种子 {ck['seed']} 与评测种子一一配对"
        pre, post = make_pre_post_processors(policy_cfg=pcfg, pretrained_path=path, preprocessor_overrides={
            "device_processor": {"device": "cuda"}, "rename_observations_processor": {"rename_map": rename}})
    if a.num_steps is not None:
        assert policy.model.config.num_steps == a.num_steps, "去噪步数覆盖未生效"
    env_pre, env_post = make_env_pre_post_processors(env_cfg=ecfg, policy_cfg=pcfg)
    bank = NoiseBank(policy, stride=pcfg.n_action_steps)
    agent, k = policy, pcfg.n_action_steps
    if a.method != "native":
        T = P["async"]
        assert T["k"] == k and T["H"] == pcfg.chunk_size, "checkpoint 与协议 async 节不符"
        assert a.method == "sync" or a.delta in T["delta_steps"], "Δ 不在协议取值内"
        agent = AsyncExecutor(policy, a.method, a.delta, T["k"], T["H"], bank)
        if a.policy == "fa":
            fa_smolvla.bind_executor(policy, agent)
        if a.extrap:
            pre = ExtrapPre(pre, post, agent)
    method = a.method + ("_ex" if a.extrap else "")
    para = yaml.safe_load(open(a.para_file or f"configs/instructions_{a.split}.yaml", encoding="utf-8")) if a.instruction == "para" else None

    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (out / "actions").mkdir(exist_ok=True)
    if a.log_state:
        (out / "states").mkdir(exist_ok=True)
    if (out / "config.yaml").exists():   # 续跑不得把不同方法/条件写进同一目录
        old = yaml.safe_load((out / "config.yaml").read_text())
        for key in ("policy", "suite", "method", "delta", "obs_size", "ckpt", "extrap", "instruction", "perturb", "split", "para_file", "num_steps", "log_state"):
            assert old.get(key, False if key == "log_state" else None) == getattr(a, key), f"{out} 已有 {key}={old.get(key)}，本次 {getattr(a, key)}"
    (out / "git_sha.txt").write_text(sha + "\n")
    (out / "config.yaml").write_text(yaml.safe_dump(dict(vars(a), policy_path=path, n_action_steps=pcfg.n_action_steps,
                                                         protocol=P["version"]), allow_unicode=True))
    csv_path = out / "episodes.csv"
    cols = ["suite", "task_id", "task", "init_state", "seed", "success", "steps", "wall_s", "n_envs", "policy",
            "method", "delta", "requests", "queue_empty", "d2a", "instruction", "perturbation"]
    done_keys = set()
    if csv_path.exists():
        assert next(csv.reader(open(csv_path))) == cols, f"{csv_path} 表头与当前版本不符"
        done_keys = {(int(r["task_id"]), int(r["seed"]), int(r["init_state"])) for r in csv.DictReader(open(csv_path))}
    else:
        csv.writer(open(csv_path, "w", newline="")).writerow(cols)

    n_batches = a.episodes_per_task // a.n_envs
    for tid in a.task_ids:
        # 已完成的 (seed, batch) 整批跳过；行按批一次写入，不会重复追加
        todo = [(s, b) for s in a.seeds for b in range(n_batches)
                if (tid, s, a.init_start + b * a.n_envs) not in done_keys]
        if not todo:
            continue
        for seed, b in todo:
            # 单批看门狗：建环境偶发卡死（d3d12/forkserver，无异常、GPU 空转），超时打印堆栈并退出，
            # 由 scripts/retry.sh 重跑，已完成的批按 done_keys 跳过。须小于 sentinel 的 10 min 空转阈值。
            faulthandler.dump_traceback_later(int(os.environ.get("EVAL_BATCH_TIMEOUT", "420")), exit=True)
            t_env = time.time()
            set_seed(seed)
            init = [a.init_start + b * a.n_envs + i for i in range(a.n_envs)]
            perts = [perturb.pert_seed(a.split, a.suite, tid, x, seed) for x in init] if a.perturb else None
            with pinned_init_states(init, P["env"]["control_freq_hz"], P["env"]["num_steps_wait"], perts):
                env = make_env(env_cfg(tid), n_envs=a.n_envs, use_async_envs=a.n_envs > 1)[a.suite][tid]
            try:
                assert set(env.call("_max_episode_steps")) == {P["env"]["max_steps"][a.suite]}, "步数上限与协议不符"
                bank.start([(a.suite, tid, x, seed) for x in init])
                call = env.call   # 原任务名须在 reset 之后读（LocalVectorEnv），见 rollout 之后
                kinds = [""] * a.n_envs
                if para is not None:   # 类型只由 (init, seed) 决定，各方法一致；三类各约 1/3
                    kinds = [PARA_KINDS[(x + seed // 1000) % 3] for x in init]
                    def paraphrased(name, *x, _call=call, _kinds=kinds, **kw):
                        r = _call(name, *x, **kw)
                        return tuple(para[r[0]][k] for k in _kinds) if name == "task_description" else r
                    env.call = paraphrased
                frames = []
                video = a.video and b == 0 and seed == a.seeds[0]
                cb = (lambda e: frames.append(np.stack(e.call("render")[: a.video]))) if video else None

                if a.log_state:
                    agent.state_log, agent.shat_log = [], []
                t0 = time.time()
                with torch.no_grad():
                    r = rollout(env, agent, env_pre, env_post, pre, post,
                                seeds=[seed + x for x in init], render_callback=cb)
                wall = time.time() - t0
                assert bool(r["done"][:, -1].all()), "存在未结束的局"
                if a.log_state:   # (T,B,8) 归一化状态；请求时刻 t；ŝ (R,B,8)（L2）
                    shs = [x for x in agent.shat_log if x[1] is not None]
                    np.savez_compressed(out / "states" / f"t{tid}_s{seed}_i{init[0]}.npz",
                                        state=torch.stack(agent.state_log).numpy(), init=init,
                                        req_t=np.array([x[0] for x in shs]),
                                        shat=torch.stack([x[1] for x in shs]).numpy() if shs else np.zeros((0,)))
                    agent.state_log = agent.shat_log = None
                task = call("task_description")[0]
                done_idx = torch.argmax(r["done"].to(int), dim=1)
                actions = r["action"].numpy()
                np.savez_compressed(out / "actions" / f"t{tid}_s{seed}_i{init[0]}.npz",
                                    action=actions, steps=done_idx.numpy() + 1, init=init)
                rows = []
                for i in range(a.n_envs):
                    n = int(done_idx[i]) + 1
                    ok = int(bool(r["success"][i, :n].any()))
                    d2 = np.diff(actions[i, :n], n=2, axis=0)   # 动作二阶差分平滑度 ‖Δ²a‖ 均值
                    d2a = round(float(np.linalg.norm(d2, axis=1).mean()), 6) if len(d2) else 0.0
                    rows.append([a.suite, tid, task, init[i], seed, ok, n, round(wall, 1), a.n_envs, a.policy,
                                 method, a.delta, (n - 1) // k + 1, 0, d2a,
                                 f"para:{kinds[i]}" if kinds[i] else "", f"pert:{perts[i]}" if perts else ""])
                    if video and i < a.video:
                        imageio.mimsave(out / "videos" / f"{a.suite}_t{tid}_i{init[i]}_s{seed}_{'ok' if ok else 'fail'}.mp4",
                                        [fr[i] for fr in frames[: n + 1]], fps=P["env"]["control_freq_hz"])
                with open(csv_path, "a", newline="") as f:
                    csv.writer(f).writerows(rows)
                vram = torch.cuda.max_memory_allocated() / 2**20
                print(f"{a.suite} task={tid} seed={seed} batch={b} sr={sum(x[5] for x in rows)}/{a.n_envs} "
                      f"wall={wall:.1f}s env+wall={time.time()-t_env:.1f}s torch_peak={vram:.0f}MiB", flush=True)
            finally:
                env.close()
                faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":   # forkserver 子进程会重新导入本文件，入口保护必须保留
    main()
