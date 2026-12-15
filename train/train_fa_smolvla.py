"""S3 训练入口：L0 / L1 / L2（见 train/fa_smolvla.py）。数据 = data/act_cache（lerobot/libero 的 Spatial+Long，
与 ACT-L 相同的帧缓存）。三种方法同数据、同步数、同 batch、同学习率、同种子（plan §4.5）。
用法：python train/train_fa_smolvla.py --mode L1 --seed 1000 --steps 4000 --out checkpoints/fa_L1_s1000
输出：<out>/final.pt（仅可训练参数 + 元数据）、<out>/train_log.csv（步、流损失、状态头损失、学习率、耗时）。
"""
import argparse, contextlib, csv, json, math, os, sys, time
from pathlib import Path

import cv2, numpy as np, torch, yaml
from huggingface_hub import snapshot_download
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.policies.factory import make_policy, make_pre_post_processors

sys.path.insert(0, str(Path(__file__).parent))
import fa_smolvla as fa

P = yaml.safe_load(open("configs/eval_protocol.yaml", encoding="utf-8"))
C = Path("data/act_cache")
H = 50


class CacheDS(torch.utils.data.Dataset):
    """一条样本 = 帧 i：两路相机、s_i、动作块 a[i:i+50]（越过回合末尾补最后一个动作并标 pad）、
    Δ ~ U{0..8}、s_{min(i+Δ, 回合末帧)}。Δ 只在样本内抽，与 i 独立。"""

    def __init__(self, rows, seed):
        self.state, self.action = np.load(C / "state.npy"), np.load(C / "action.npy")
        self.ep, self.task = np.load(C / "episode.npy"), np.load(C / "task.npy")
        self.off = np.load(C / "offsets.npy")
        meta = yaml.safe_load(open(C / "meta.yaml", encoding="utf-8"))
        self.text = {int(k): v[1] for k, v in meta["tasks"].items()}
        last = {}
        for i, e in enumerate(self.ep):
            last[int(e)] = i
        self.last = np.array([last[int(e)] for e in self.ep])
        first = {}
        for i in range(len(self.ep) - 1, -1, -1):
            first[int(self.ep[i])] = i
        self.first = np.array([first[int(e)] for e in self.ep])   # 回合首帧下标（L2h 历史状态在回合开头截断复制）
        self.rows, self.seed, self.f = rows, seed, None

    def __len__(self):
        return len(self.rows)

    def img(self, i, cam):
        if self.f is None:
            self.f = open(C / "frames.bin", "rb")
        a, b = self.off[i * 2 + cam], self.off[i * 2 + cam + 1]
        self.f.seek(a)
        bgr = cv2.imdecode(np.frombuffer(self.f.read(b - a), np.uint8), cv2.IMREAD_COLOR)
        return torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)   # uint8 CHW

    def __getitem__(self, k):
        i = int(self.rows[k]); end = int(self.last[i])
        idx = np.minimum(np.arange(i, i + H), end)
        pad = np.arange(i, i + H) > end
        d = int(torch.randint(0, fa.DMAX + 1, (1,)).item())   # worker 内 torch 随机流由 DataLoader 生成器决定
        return dict(im1=self.img(i, 0), im2=self.img(i, 1), state=torch.from_numpy(self.state[i]),
                    state_f=torch.from_numpy(self.state[min(i + d, end)]),
                    state_h1=torch.from_numpy(self.state[max(i - 1, int(self.first[i]))]),
                    state_h2=torch.from_numpy(self.state[max(i - 2, int(self.first[i]))]), fvalid=bool(i + d <= end), action=torch.from_numpy(self.action[idx]),
                    pad=torch.from_numpy(pad), delta=d, task=self.text[int(self.task[i])])


def build_policy():
    pc = P["policy"]["main"]
    path = snapshot_download(pc["repo"], revision=pc["revision"], local_files_only=True)
    cfg = PreTrainedConfig.from_pretrained(path); cfg.pretrained_path = path; cfg.device = "cuda"
    ecfg = LiberoEnvConfig(task="libero_spatial", task_ids=[0])
    policy = make_policy(cfg=cfg, env_cfg=ecfg, rename_map=pc["rename_map"])
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=path, preprocessor_overrides={
        "device_processor": {"device": "cuda"}, "rename_observations_processor": {"rename_map": pc["rename_map"]}})
    # 加载权重后 VLM 的 requires_grad 会被重新打开（实测 393M 可训练）；按 SmolVLA 默认只训动作专家重新冻结
    w = policy.model.vlm_with_expert
    w.train_expert_only, w.freeze_vision_encoder = True, True
    w.set_requires_grad(); policy.model.set_requires_grad()
    assert not any(q.requires_grad for q in w.vlm.parameters()), "VLM 未冻结"
    return policy, pre, post, cfg


def norm_stats(pre):
    """取预处理流水线里状态/动作的归一化统计（MEAN_STD 或 MIN_MAX），返回 (fn_state, fn_action)。"""
    for st in getattr(pre, "steps", []):
        if hasattr(st, "stats") and st.stats and "observation.state" in st.stats:
            return st
    raise RuntimeError("找不到归一化步骤")


def to_policy_batch(pre, b, hist=False):
    raw = {"observation.images.image": b["im1"].cuda().float() / 255, "observation.images.image2": b["im2"].cuda().float() / 255,
           "observation.state": b["state"].cuda(), "action": b["action"].cuda(), "task": list(b["task"])}
    out = pre(raw)
    # 未来状态用同一流水线归一化（单独过一遍，只取 state）
    fut = pre({**raw, "observation.state": b["state_f"].cuda()})["observation.state"]
    if hist:   # L2h：s_{t-1}、s_{t-2} 同一流水线归一化
        h = tuple(pre({**raw, "observation.state": b[k].cuda()})["observation.state"][:, :8].float() for k in ("state_h1", "state_h2"))
        return out, fut, h
    return out, fut


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=fa.MODES, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--new-lr", type=float, default=None, help="新增模块（Δ 嵌入、状态头）单独参数组的学习率；默认同 --lr（v1 行为）")
    ap.add_argument("--head-w", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", required=True)
    ap.add_argument("--loss-dims", type=int, choices=(7, 32), default=7, help="流损失计入的动作维数；7=v1，32=含补零维（对齐底座训练口径）")
    ap.add_argument("--head-mask", action="store_true", help="I1：状态头损失只用 i+Δ≤回合末 的样本（v1 默认不遮罩）")
    ap.add_argument("--val-det", action="store_true", help="验证用固定随机种子并在 step 0 先验证一次（写 step0_val.json）；不扰动训练随机流")
    ap.add_argument("--val-frac", type=float, default=0.05, help="按回合留出的验证集比例（只报损失）")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    policy, pre, post, cfg = build_policy()
    adapter = fa.attach(policy, a.mode)
    policy.train()
    params = [p for p in policy.model.parameters() if p.requires_grad]
    new_ids = {id(p) for p in adapter.parameters()}
    groups = [{"params": [p for p in params if id(p) not in new_ids], "lr": a.lr}]
    if new_ids:
        groups.append({"params": [p for p in params if id(p) in new_ids], "lr": a.new_lr if a.new_lr is not None else a.lr})
    n_tr = sum(p.numel() for p in params)
    print(f"mode={a.mode} 可训练参数 {n_tr/1e6:.1f}M（含 adapter {sum(p.numel() for p in adapter.parameters())/1e6:.2f}M）", flush=True)

    ep = np.load(C / "episode.npy"); eps = np.unique(ep)
    rs = np.random.default_rng(0)   # 验证回合划分与种子无关，三方法一致
    val_eps = set(rs.choice(eps, max(1, int(len(eps) * a.val_frac)), replace=False).tolist())
    is_val = np.isin(ep, list(val_eps))
    tr_rows, va_rows = np.where(~is_val)[0], np.where(is_val)[0]
    g = torch.Generator().manual_seed(a.seed)
    dl = torch.utils.data.DataLoader(CacheDS(tr_rows, a.seed), batch_size=a.bs, shuffle=True, generator=g,
                                     num_workers=a.workers, drop_last=True, persistent_workers=True, prefetch_factor=4)
    va_idx = np.random.default_rng(1).choice(va_rows, 256, replace=False)
    va_dl = torch.utils.data.DataLoader(CacheDS(va_idx, 0), batch_size=a.bs, shuffle=False, num_workers=4)

    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    logf = open(out / "train_log.csv", "w", newline=""); log = csv.writer(logf)
    log.writerow(["step", "flow_loss", "head_loss", "lr", "sec", "split", "flow7"])

    def step_loss(b):
        if a.mode == "L2h":
            batch, fut, hist = to_policy_batch(pre, b, hist=True)
        else:
            (batch, fut), hist = to_policy_batch(pre, b), None
        m = policy.model
        images, img_masks = policy.prepare_images(batch)
        state = policy.prepare_state(batch)
        actions = policy.prepare_action(batch)
        delta = b["delta"].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses, pmask, head = m.fa_forward(images, img_masks, batch["observation.language.tokens"],
                                               batch["observation.language.attention_mask"], state, actions, delta,
                                               s_future=fut[:, :fa.S_DIM].float(),
                                               s_mask=b["fvalid"].cuda() if a.head_mask else None, hist=hist)
        valid = (~b["pad"].cuda() & ~pmask).unsqueeze(-1).float()
        flow7 = (losses[:, :, :fa.A_DIM] * valid).sum() / (valid.sum() * fa.A_DIM).clamp_min(1)
        if a.loss_dims == 7:
            flow = flow7
        else:
            flow = (losses[:, :, :a.loss_dims] * valid).sum() / (valid.sum() * a.loss_dims).clamp_min(1)
        return flow, head, flow7

    def evaluate():
        """验证集平均 (流损失[训练口径], 流损失[7 维口径], 状态头损失)。--val-det 时固定种子且不改动训练随机流。"""
        policy.eval(); fl, f7, hd, n = 0.0, 0.0, 0.0, 0
        with contextlib.ExitStack() as es:
            if a.val_det:
                es.enter_context(torch.random.fork_rng(devices=[0])); torch.manual_seed(12345)
            with torch.no_grad():
                for vb in va_dl:
                    f_, h_, g_ = step_loss(vb); fl += float(f_); f7 += float(g_); hd += float(h_) if h_ is not None else 0; n += 1
        policy.train()
        return fl / n, f7 / n, hd / n

    t0, s, it = time.time(), 0, iter(dl)
    if a.val_det:
        v = evaluate()
        log.writerow([0, v[0], v[2] if a.mode in fa.HEAD_MODES else "", "", 0, "val", v[1]]); logf.flush()
        json.dump(dict(flow_val=v[0], flow7_val=v[1], head_val=v[2], loss_dims=a.loss_dims, mode=a.mode), open(out / "step0_val.json", "w"))
        print(f"[val] step 0 flow={v[0]:.4f} flow7={v[1]:.4f}", flush=True)
    while s < a.steps:
        try:
            b = next(it)
        except StopIteration:
            it = iter(dl); b = next(it)
        flow, head, flow7 = step_loss(b)
        loss = flow + (a.head_w * head if head is not None else 0)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0); opt.step(); sched.step(); s += 1
        if s % 50 == 0 or s == 1:
            hl = float(head) if head is not None else ""
            log.writerow([s, float(flow), hl, sched.get_last_lr()[0], round(time.time() - t0, 1), "train", float(flow7)]); logf.flush()
            print(f"step {s} flow={float(flow):.4f} head={hl} {(time.time()-t0)/s:.3f}s/step", flush=True)
        if s % 500 == 0 or s == a.steps:
            v = evaluate()
            log.writerow([s, v[0], v[2] if a.mode in fa.HEAD_MODES else "", "", round(time.time() - t0, 1), "val", v[1]]); logf.flush()
            print(f"[val] step {s} flow={v[0]:.4f} flow7={v[1]:.4f}", flush=True)
    torch.save({"mode": a.mode, "seed": a.seed, "steps": a.steps, "args": vars(a), "params": fa.trainable_state(policy)},
               out / "final.pt")
    print("DONE", out / "final.pt", flush=True)


if __name__ == "__main__":
    main()
