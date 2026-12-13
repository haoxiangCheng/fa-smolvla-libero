"""E1 非 VLA 基线 ACT-L：语言条件行为克隆（LeRobot ACT + 冻结 CLIP 语言 token，见 act_lang.py），Spatial+Long。
先跑 train/prep_act_data.py 生成缓存。用法：python train/train_act_lang.py --seed 1000
输出 results/E1/act_lang_s<seed>/{config.yaml, train_metrics.csv, val_metrics.csv, git_sha.txt}，
checkpoints/act_lang_s<seed>/{last.pt（含优化器，断点续训）, final.pt}。
验证集：每任务 episode 号最大的 3 局（不参与训练与归一化统计）；指标为离线动作 L1（潜变量置零，即部署方式）。
"""
import argparse, csv, math, subprocess, time
from pathlib import Path
import cv2, numpy as np, torch, yaml

from act_lang import CAMS, TEXT_REPO, Norm, encode_text, make_policy

CACHE = Path("data/act_cache")


class Frames(torch.utils.data.Dataset):
    def __init__(self, blob, offsets, state, action, end, H):
        self.blob, self.off, self.state, self.action, self.end, self.H = blob, offsets, state, action, end, H

    def __len__(self):
        return len(self.state)

    def __getitem__(self, i):
        cv2.setNumThreads(0)
        imgs = []
        for c in range(2):
            a, b = self.off[2 * i + c], self.off[2 * i + c + 1]
            bgr = cv2.imdecode(self.blob[a:b], cv2.IMREAD_COLOR)
            imgs.append(torch.from_numpy(bgr[:, :, ::-1].copy()).permute(2, 0, 1))
        n = min(self.H, self.end[i] - i)   # 本局剩余步数
        act = np.zeros((self.H, 7), np.float32)
        act[:n] = self.action[i:i + n]
        pad = np.arange(self.H) >= n
        return imgs[0], imgs[1], torch.from_numpy(self.state[i].copy()), torch.from_numpy(act), torch.from_numpy(pad), i


class Sampler(torch.utils.data.Sampler):
    """按步号确定批次：续训后的采样序列与不中断时一致。"""

    def __init__(self, idx, bs, seed, start, steps):
        self.idx, self.bs, self.seed, self.start, self.steps = idx, bs, seed, start, steps

    def __len__(self):
        return self.steps - self.start

    def __iter__(self):
        for step in range(self.start, self.steps):
            rng = np.random.default_rng([self.seed, step])
            yield self.idx[rng.integers(0, len(self.idx), self.bs)].tolist()


def batch_to_model(b, norm, lang, task, device="cuda"):
    img0, img1, state, act, pad, i = b
    out = {c: norm.image(x.to(device, non_blocking=True).float() / 255) for c, x in zip(CAMS, (img0, img1))}
    out["observation.state"] = norm.state(state.to(device))
    out["observation.environment_state"] = lang[task[i]]
    out["action"] = norm.action(act.to(device))
    out["action_is_pad"] = pad.to(device)
    return out


@torch.no_grad()
def validate(policy, loader, norm, lang, task, suite_of_frame):
    policy.eval()
    tot = {s: [0.0, 0.0, 0.0, 0.0] for s in ("libero_spatial", "libero_10")}  # L1和, 项数, 夹爪对数, 步数
    for b in loader:
        x = batch_to_model(b, norm, lang, task)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = policy.predict_action_chunk(dict(x)).float()
        ok = ~x["action_is_pad"]
        err = (pred - x["action"]).abs().sum(-1) * ok
        grip = ((norm.unaction(pred)[..., 6] > 0) == (norm.unaction(x["action"])[..., 6] > 0)) & ok
        i = b[-1].numpy()
        for s, v in tot.items():
            m = torch.from_numpy(suite_of_frame[i] == s).to(ok.device)
            v[0] += err[m].sum().item(); v[1] += ok[m].sum().item() * 7
            v[2] += grip[m].sum().item(); v[3] += ok[m].sum().item()
    policy.train()
    r = {f"l1_{s}": v[0] / v[1] for s, v in tot.items()}
    r.update({f"grip_acc_{s}": v[2] / v[3] for s, v in tot.items()})
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--val-per-task", type=int, default=3)
    ap.add_argument("--run", default=None)
    a = ap.parse_args()
    run = a.run or f"act_lang_s{a.seed}"
    out = Path("results/E1") / run; ck = Path("checkpoints") / run
    out.mkdir(parents=True, exist_ok=True); ck.mkdir(parents=True, exist_ok=True)
    if (ck / "final.pt").exists():
        print("final.pt 已存在，跳过"); return
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True; torch.set_float32_matmul_precision("high")

    meta = yaml.safe_load((CACHE / "meta.yaml").read_text())
    off = np.load(CACHE / "offsets.npy")
    state, action = np.load(CACHE / "state.npy"), np.load(CACHE / "action.npy")
    task, ep = np.load(CACHE / "task.npy"), np.load(CACHE / "episode.npy")
    blob = np.fromfile(CACHE / "frames.bin", np.uint8)
    assert len(state) == meta["frames"] and off[-1] == len(blob)
    last = np.flatnonzero(np.r_[ep[1:] != ep[:-1], True]) + 1
    end = np.repeat(last, np.diff(np.r_[0, last]))
    val_eps = np.concatenate([np.unique(ep[task == t])[-a.val_per_task:] for t in np.unique(task)])
    is_val = np.isin(ep, val_eps)
    tr, va = np.flatnonzero(~is_val), np.flatnonzero(is_val)[::4]   # 验证每 4 帧取 1
    suite_of_frame = np.array([meta["tasks"][t][0] for t in task])

    ids = sorted(meta["tasks"])
    emb = encode_text([meta["tasks"][t][1] for t in ids])
    mean = emb.mean(0)
    stats = {"state_mean": torch.from_numpy(state[tr].mean(0)), "state_std": torch.from_numpy(state[tr].std(0) + 1e-6),
             "action_mean": torch.from_numpy(action[tr].mean(0)), "action_std": torch.from_numpy(action[tr].std(0) + 1e-6),
             "lang_mean": mean, "lang_std": (emb - mean).pow(2).mean().sqrt()}
    norm = Norm(stats)
    lang = torch.zeros(max(ids) + 1, emb.shape[1])
    lang[ids] = emb
    lang = norm.lang(lang.cuda())
    task_t = torch.from_numpy(task).cuda()

    policy = make_policy()
    opt = torch.optim.AdamW(policy.get_optim_params(), lr=a.lr, weight_decay=1e-4, fused=True)
    for g in opt.param_groups:   # get_optim_params 给骨干单设了默认学习率，统一为 --lr
        g["lr"] = a.lr
    start = 0
    if (ck / "last.pt").exists():
        c = torch.load(ck / "last.pt", map_location="cpu", weights_only=False)
        policy.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); start = c["step"]
        torch.manual_seed(a.seed + start)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (out / "git_sha.txt").write_text(sha + "\n")
    (out / "config.yaml").write_text(yaml.safe_dump(dict(
        vars(a), run=run, total_steps=a.steps, text_encoder=TEXT_REPO, chunk_size=50, n_action_steps=10,
        dataset=f"lerobot/libero@{meta['snapshot']}", train_frames=int(len(tr)), val_episodes=val_eps.tolist()),
        allow_unicode=True))

    def writer(path, cols):
        rows = []
        if path.exists():   # 续训时丢弃断点之后的行
            rows = [r for r in csv.DictReader(open(path)) if int(r["step"]) <= start]
        f = open(path, "w", newline=""); w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows); f.flush()
        return f, w

    mf, mw = writer(out / "train_metrics.csv", ["step", "loss", "l1", "kld", "steps_per_s"])
    vf, vw = writer(out / "val_metrics.csv", ["step", "l1_libero_spatial", "l1_libero_10",
                                              "grip_acc_libero_spatial", "grip_acc_libero_10"])
    ds = Frames(blob, off, state, action, end, 50)
    loader = torch.utils.data.DataLoader(ds, batch_sampler=Sampler(tr, a.batch_size, a.seed, start, a.steps),
                                         num_workers=a.workers, pin_memory=True, prefetch_factor=4)
    val_loader = torch.utils.data.DataLoader(ds, batch_size=a.batch_size, sampler=va.tolist(), num_workers=4)

    def save(path, step, with_opt):
        d = {"model": policy.state_dict(), "stats": stats, "step": step, "seed": a.seed}
        if with_opt:
            d["opt"] = opt.state_dict()
        torch.save(d, str(path) + ".tmp"); Path(str(path) + ".tmp").replace(path)

    policy.train()
    acc, t0, step = torch.zeros(3, device="cuda"), time.time(), start
    for b in loader:
        x = batch_to_model(b, norm, lang, task_t)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, parts = policy(x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        opt.step()
        step += 1
        acc += torch.tensor([loss.item(), parts["l1_loss"], parts.get("kld_loss", 0.0)], device="cuda")
        if step % 100 == 0:
            n = 100 if step - start >= 100 else step - start
            l, l1, kld = (acc / n).tolist()
            assert math.isfinite(l), f"step {step}: loss={l}"
            mw.writerow(dict(step=step, loss=round(l, 5), l1=round(l1, 5), kld=round(kld, 6),
                             steps_per_s=round(n / (time.time() - t0), 2))); mf.flush()
            print(f"step {step} loss {l:.4f} l1 {l1:.4f} kld {kld:.5f} {n / (time.time() - t0):.1f} it/s", flush=True)
            acc.zero_(); t0 = time.time()
        if step % a.eval_every == 0 or step == a.steps:
            r = validate(policy, val_loader, norm, lang, task_t, suite_of_frame)
            vw.writerow(dict(step=step, **{k: round(v, 5) for k, v in r.items()})); vf.flush()
            print("val", step, r, flush=True)
            save(ck / "last.pt", step, True)
            t0 = time.time() if step % 100 == 0 else t0
    save(ck / "final.pt", step, False)
    (ck / "last.pt").unlink(missing_ok=True)
    print("done", step)


if __name__ == "__main__":
    main()
