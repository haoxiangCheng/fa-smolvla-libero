"""S3 审计补证 0b（诊断用，不进正式结果，不据此在 test 上挑配方）。
A 补零维：同噪声、同 val 样本跑底座 / L0 三种子的 sample_actions（32 维），看 7..31 维输出幅度、
  前 10 步前 7 维对示范的 MSE；再把 7..31 在每个去噪步钉 0，看有效维变化。
B 状态头单独训：FAAdapter("L2").head 同结构，纯向量、只用训练回合，lr1e-3、1 万步、3 种子；
  分“rotvec 就近对齐”与“不对齐”两种目标；在与 state_head_err.py 相同的验证样本上复评。
用法（项目根）：python eval/diag_s3.py   # 写 results/S3/diag_padding.csv、diag_state_head.csv
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "train")
sys.path.insert(0, "eval")
import fa_smolvla as fa
from state_head_err import errors
from train_fa_smolvla import C, CacheDS, build_policy, norm_stats, to_policy_batch

OUT = Path("results/S3")


def split():
    ep = np.load(C / "episode.npy")
    eps = np.unique(ep)
    val = np.random.default_rng(0).choice(eps, max(1, int(len(eps) * 0.05)), replace=False)
    return ep, np.isin(ep, val)


def padding_diag(policy, pre, names=("base", "fa_L0_s1000", "fa_L0_s2000", "fa_L0_s3000"), out=None):
    _, is_val = split()
    va_idx = np.random.default_rng(1).choice(np.where(is_val)[0], 256, replace=False)
    dl = torch.utils.data.DataLoader(CacheDS(va_idx, 0), batch_size=32, shuffle=False, num_workers=4)
    batches = list(dl)
    fa.attach(policy, "L0")
    m = policy.model
    policy.eval()
    params = dict(m.named_parameters())
    base = {k: v.detach().cpu().clone() for k, v in params.items() if v.requires_grad}
    orig_euler = fa.euler_integrate

    def clamped(fn, noise, num_steps, **kw):
        # 7..31 起点置 0 且速度置 0 即全程钉 0；不用 hard_prefix（它产生二维时间，原版 embed_suffix 不收）。
        keep = torch.ones_like(noise)
        keep[..., fa.A_DIM:] = 0
        return orig_euler(fn, noise * keep, num_steps, velocity_scale=keep)

    def run(clamp):
        fa.euler_integrate = clamped if clamp else orig_euler
        g = torch.Generator().manual_seed(123)
        outs, tgts, pads = [], [], []
        with torch.no_grad():
            for b in batches:
                batch, _ = to_policy_batch(pre, b)
                images, masks = policy.prepare_images(batch)
                state = policy.prepare_state(batch)
                actions = policy.prepare_action(batch)
                noise = torch.randn((state.shape[0], m.config.chunk_size, m.config.max_action_dim), generator=g)
                o = m.sample_actions(images, masks, batch["observation.language.tokens"],
                                     batch["observation.language.attention_mask"], state, noise=noise.cuda())
                outs.append(o.float().cpu()); tgts.append(actions[..., :fa.A_DIM].float().cpu()); pads.append(b["pad"])
        fa.euler_integrate = orig_euler
        return torch.cat(outs), torch.cat(tgts), torch.cat(pads)

    rows = ["model,clamp,pad_abs_mean,pad_abs_p99,mse_first10,mse_all,eff_rmsdiff_vs_unclamped_first10"]
    for name in names:
        sd = base
        if name != "base":
            ck = torch.load(f"checkpoints/{name}/final.pt", map_location="cpu", weights_only=False)
            assert set(ck["params"]) == set(base), "L0 ckpt 参数集合与底座可训练参数不一致"
            sd = ck["params"]
        with torch.no_grad():
            for k, v in sd.items():
                params[k].copy_(v.to(params[k].device, params[k].dtype))
        free = None
        for clamp in (False, True):
            o, t, pad = run(clamp)
            valid = (~pad).unsqueeze(-1).float()
            se = (o[..., :fa.A_DIM] - t) ** 2 * valid
            mse10 = float(se[:, :10].sum() / (valid[:, :10].sum() * fa.A_DIM))
            mse = float(se.sum() / (valid.sum() * fa.A_DIM))
            pd = o[..., fa.A_DIM:].abs()
            p99 = float(np.quantile(pd.numpy(), 0.99))
            diff = "" if free is None else f"{float(((o - free)[:, :10, :fa.A_DIM] ** 2).mean().sqrt()):.4f}"
            free = o if free is None else free
            rows.append(f"{name},{int(clamp)},{float(pd.mean()):.4f},{p99:.4f},{mse10:.5f},{mse:.5f},{diff}")
            print(rows[-1], flush=True)
    (out or OUT / "diag_padding.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def state_head_diag(pre):
    s = np.load(C / "state.npy").astype(np.float64)
    a = np.load(C / "action.npy").astype(np.float64)
    ep, is_val = split()
    step = norm_stats(pre)
    stat = {k: {n: np.asarray(torch.as_tensor(v).cpu(), dtype=np.float64) for n, v in step.stats[k].items()
                if n in ("mean", "std")} for k in ("observation.state", "action")}
    sm, ss = stat["observation.state"]["mean"], stat["observation.state"]["std"]
    am, as_ = stat["action"]["mean"], stat["action"]["std"]
    sn = torch.from_numpy((s - sm) / (ss + 1e-8)).float().cuda()
    an = torch.from_numpy((a - am) / (as_ + 1e-8)).float().cuda()
    N = len(ep)
    last = np.zeros(N, dtype=np.int64)
    for e in np.unique(ep):
        ix = np.flatnonzero(ep == e)
        last[ix] = ix[-1]
    last_t = torch.from_numpy(last).cuda()
    tr = torch.from_numpy(np.flatnonzero(~is_val)).cuda()
    st_raw = torch.from_numpy(s).float().cuda()
    smt, sst = torch.from_numpy(sm).float().cuda(), torch.from_numpy(ss).float().cuda()

    def align(fut, ref):
        """rotvec 取 r 与 r·(1−2π/|r|) 两个等价表示中离当前姿态近的一个。"""
        r, q = fut[:, 3:6], ref[:, 3:6]
        n = r.norm(dim=1, keepdim=True).clamp_min(1e-8)
        alt = r * (1 - 2 * math.pi / n)
        pick = ((alt - q).norm(dim=1, keepdim=True) < (r - q).norm(dim=1, keepdim=True))
        out = fut.clone()
        out[:, 3:6] = torch.where(pick, alt, r)
        return out

    def prefix_of(i, d):
        j = torch.minimum(i[:, None] + torch.arange(fa.DMAX, device=i.device)[None], last_t[i][:, None])
        keep = torch.arange(fa.DMAX, device=i.device)[None] < d[:, None]
        return torch.where(keep[..., None], an[j], 0.0)

    rows = ["delta,method,n,pos_err_cm,rot_err_rad"]
    for aligned in (True, False):
        per_seed = {D: [] for D in (2, 4, 8)}
        tag = "solo_aligned" if aligned else "solo_raw"
        for seed in (1000, 2000, 3000):
            torch.manual_seed(seed)
            head = fa.FAAdapter("L2", 8, 32).cuda()
            opt = torch.optim.AdamW(head.head.parameters(), lr=1e-3, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10000)
            for it in range(10000):
                i = tr[torch.randint(0, len(tr), (1024,), device="cuda")]
                d = torch.randint(0, fa.DMAX + 1, (1024,), device="cuda")
                ok = (i + d) <= last_t[i]
                i, d = i[ok], d[ok]
                fut = st_raw[i + d]
                if aligned:
                    fut = align(fut, st_raw[i])
                tgt = (fut - smt) / (sst + 1e-8)
                loss = torch.nn.functional.mse_loss(head.predict_state(sn[i], prefix_of(i, d), d), tgt)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
            head.eval()
            for D in (2, 4, 8):
                ix = np.flatnonzero(is_val[:-D] & (ep[:-D] == ep[D:]))
                i = torch.from_numpy(ix).cuda()
                d = torch.full_like(i, D)
                with torch.no_grad():
                    out = head.predict_state(sn[i], prefix_of(i, d), d).cpu().numpy()
                p, r = errors(out * (ss + 1e-8) + sm, s[ix + D])
                per_seed[D].append((p, r))
                rows.append(f"{D},{tag}_s{seed},{len(ix)},{p:.3f},{r:.4f}")
            print(tag, seed, "final loss", float(loss), flush=True)
        for D in (2, 4, 8):
            p, r = np.mean(per_seed[D], axis=0)
            rows.append(f"{D},{tag}_mean,{sum(is_val[:-D] & (ep[:-D] == ep[D:]))},{p:.3f},{r:.4f}")
    (OUT / "diag_state_head.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))


if __name__ == "__main__":
    policy, pre, _, _ = build_policy()
    if len(sys.argv) > 2 and sys.argv[1] == "--t2":   # T2 闸门 A②：python eval/diag_s3.py --t2 T2/A1 T2/A2 ...（只做补零维诊断）
        Path("results/T2").mkdir(parents=True, exist_ok=True)
        padding_diag(policy, pre, ("base",) + tuple(sys.argv[2:]), Path("results/T2/diag_padding_A.csv"))
        sys.exit(0)
    padding_diag(policy, pre)
    state_head_diag(pre)
