"""S3 单测（plan §4）：标签与下标、零初始化等价、硬前缀、梯度回传、Skip 时序下块索引对齐。
用法：python train/tests/test_fa.py   （需 GPU 与 data/act_cache）
"""
import sys
from pathlib import Path

import numpy as np, torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "eval"))
import fa_smolvla as fa
from train_fa_smolvla import CacheDS, build_policy, to_policy_batch, C, H


def check(name, ok, info=""):
    print(("PASS " if ok else "FAIL ") + name, info, flush=True)
    if not ok:
        check.failed += 1
check.failed = 0


def main():
    torch.manual_seed(0)
    st, ac, ep = np.load(C / "state.npy"), np.load(C / "action.npy"), np.load(C / "episode.npy")
    ends = np.where(np.diff(ep) != 0)[0]          # 回合末帧
    rows = np.array([0, 5, ends[3] - 20, ends[3] - 3, ends[3]])
    ds = CacheDS(rows, 0)
    # 1 标签与下标：块首=当前帧动作；越过回合末尾补末帧动作且标 pad；未来状态不跨回合
    for k, i in enumerate(rows):
        it = ds[k]; end = ends[np.searchsorted(ends, i)]
        n_in = min(H, end - i + 1)
        ok = np.allclose(it["action"][0], ac[i]) and np.allclose(it["action"][n_in - 1], ac[i + n_in - 1]) \
            and bool(it["pad"][:n_in].sum() == 0) and int(it["pad"].sum()) == H - n_in \
            and (n_in == H or np.allclose(it["action"][-1], ac[end])) \
            and bool(it["fvalid"]) == bool(i + it["delta"] <= end) and np.allclose(it["state_f"], st[min(i + it["delta"], end)]) and np.allclose(it["state"], st[i])
        check(f"标签下标 row={i} Δ={it['delta']} 有效={n_in}", ok)

    policy, pre, post, cfg = build_policy(); policy.eval()
    b = torch.utils.data.default_collate([ds[0], ds[1], ds[2], ds[3]])
    batch, fut = to_policy_batch(pre, b)
    m = policy.model
    images, img_masks = policy.prepare_images(batch); state = policy.prepare_state(batch)
    lt, lm = batch["observation.language.tokens"], batch["observation.language.attention_mask"]
    noise = torch.randn(4, cfg.chunk_size, cfg.max_action_dim, device="cuda")
    with torch.no_grad():
        base = m.sample_actions(images, img_masks, lt, lm, state, noise=noise.clone())
    _, _, hist = to_policy_batch(pre, b, hist=True)
    for mode in ("L1", "L2", "L2h"):
        fa.attach(policy, mode)
        with torch.no_grad():
            m._fa_ctx = None
            out0 = m.sample_actions(images, img_masks, lt, lm, state, noise=noise.clone())
            # 2 零初始化：未训练、无在途动作时与底座逐元素一致
            check(f"{mode} 零初始化等价", torch.allclose(out0, base, atol=1e-4), f"maxdiff={float((out0-base).abs().max()):.2e}")
            pref = torch.randn(4, 4, fa.A_DIM, device="cuda")
            m._fa_ctx = (pref, 4)
            out4 = m.sample_actions(images, img_masks, lt, lm, state, noise=noise.clone())
            # 3 硬前缀：前 Δ 个位置严格等于在途动作，其余位置有限
            check(f"{mode} 硬前缀钉住", torch.equal(out4[:, :4, :fa.A_DIM], pref) and bool(torch.isfinite(out4).all()))
        # 4 梯度：一次反传后 Δ 嵌入、状态头与动作专家都有非零梯度；VLM 无梯度
        policy.train(); m.zero_grad(set_to_none=True)
        actions = policy.prepare_action(batch); delta = b["delta"].cuda().clamp_min(1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            losses, pmask, head = m.fa_forward(images, img_masks, lt, lm, state, actions, delta, s_future=fut[:, :8].float(), hist=hist)
        valid = (~b["pad"].cuda() & ~pmask).unsqueeze(-1).float()
        loss = (losses[:, :, :7] * valid).sum() / valid.sum() + (head if head is not None else 0)
        loss.backward()
        gn = lambda mod: sum(float(p.grad.abs().sum()) for p in mod.parameters() if p.grad is not None)
        if mode in fa.HEAD_MODES:   # I1：状态头遮罩。零初始化时 ŝ=s，逐样本误差可手算
            with torch.autocast("cuda", dtype=torch.bfloat16):
                mk = torch.tensor([True, False, True, False], device="cuda")
                _, _, hm = m.fa_forward(images, img_masks, lt, lm, state, actions, delta, s_future=fut[:, :8].float(), s_mask=mk)
                _, _, h0 = m.fa_forward(images, img_masks, lt, lm, state, actions, delta, s_future=fut[:, :8].float(), s_mask=~mk | mk & False)
                _, _, hz = m.fa_forward(images, img_masks, lt, lm, state, actions, delta, s_future=fut[:, :8].float(), s_mask=torch.zeros(4, dtype=torch.bool, device="cuda"))
            per = ((state[:, :8].float() - fut[:, :8].float()) ** 2).mean(-1)
            check("I1 状态头遮罩=子集均值", abs(float(hm) - float(per[mk].mean())) < 1e-5 and abs(float(h0) - float(per[~mk].mean())) < 1e-5, f"{float(hm):.3e} vs {float(per[mk].mean()):.3e}")
            check("I1 全遮罩为 0 且有限", float(hz) == 0.0)
        check(f"{mode} Δ嵌入有梯度", gn(m.fa.delta_emb) > 0)
        if mode in fa.HEAD_MODES:
            check(f"{mode} 状态头有梯度", gn(m.fa.head) > 0)
        if mode == "L2h":   # 头对历史敏感（首层历史列权重有梯度），且头输入维数正确
            ad = m.fa; s8 = state[:, :8].float(); pf = torch.zeros(4, fa.DMAX, fa.A_DIM, device="cuda")
            with torch.no_grad():
                nn_ = torch.nn.init
                nn_.normal_(ad.head[-1].weight, std=0.1)   # 打破零初始化，检查输出确实依赖历史
                o1 = ad.predict_state(s8, pf, delta, (s8, s8)); o2 = ad.predict_state(s8, pf, delta, (s8 - 0.1, s8 - 0.2))
            check("L2h 输出依赖历史", float((o1 - o2).abs().max()) > 1e-4)
            ad.zero_grad(); ad.predict_state(s8, pf, delta, (s8 - 0.1, s8 - 0.2)).sum().backward()   # 零初始化时首层无梯度，故破坏后再查
            check("L2h 历史列有梯度", float(ad.head[0].weight.grad[:, -2 * fa.S_DIM:].abs().sum()) > 0)
            check("L2h hist=None 等价零速度", torch.equal(ad.predict_state(s8, pf, delta, None), ad.predict_state(s8, pf, delta, (s8, s8))))
        check(f"{mode} 动作专家有梯度", gn(m.vlm_with_expert.lm_expert) > 0)
        check(f"{mode} VLM 无梯度", all(p.grad is None for p in m.vlm_with_expert.vlm.parameters()))
        # 前缀位置不计损失：pmask 前 Δ 为真
        check(f"{mode} 前缀掩码", bool((pmask.sum(1) == delta).all()))
        policy.eval()
        # 重新加载干净底座给下一个 mode
        policy, pre, post, cfg = build_policy(); policy.eval(); m = policy.model

    # 5 Skip 时序：执行器在请求时刻给出的在途动作 = 旧块中 t..t+Δ-1 的动作；新块从索引 Δ 执行
    from async_executor import AsyncExecutor

    class Dummy(torch.nn.Module):
        def __init__(s): super().__init__(); s.calls = 0
        def reset(s): pass
        def predict_action_chunk(s, batch):
            s.calls += 1
            return torch.arange(50).float().view(1, 50, 1).repeat(1, 1, 7) + 1000 * s.calls
    d = Dummy(); ag = AsyncExecutor(d, "skip", 4, 10, 50); seen = {}
    orig = d.predict_action_chunk
    def wrapped(batch):
        fl = ag.in_flight(); seen[ag.t] = None if fl is None else fl[0, :, 0].tolist(); return orig(batch)
    d.predict_action_chunk = wrapped
    acts = [float(ag.select_action({})[0, 0]) for _ in range(25)]
    check("执行器在途动作", seen[10] == [1010.0, 1011.0, 1012.0, 1013.0] and acts[10:14] == [1010.0, 1011.0, 1012.0, 1013.0]
          and acts[14] == 2004.0, f"seen10={seen[10]} acts10-14={acts[10:15]}")
    # 6 L2h 历史：数据集回合开头截断复制；执行器请求时刻历史 = 前 1、前 2 个控制步的状态
    first = np.r_[0, ends[:-1] + 1]
    ds2 = CacheDS(np.array([first[0], first[0] + 1, first[0] + 2, first[1] + 1, 7]), 0)
    ok = True
    for k, i in enumerate(ds2.rows):
        f0 = int(first[np.searchsorted(ends, i)]); it = ds2[k]
        ok &= np.allclose(it["state_h1"], st[max(i - 1, f0)]) and np.allclose(it["state_h2"], st[max(i - 2, f0)])
    check("L2h 数据集历史（回合开头截断）", bool(ok))
    class Dummy2(torch.nn.Module):
        def reset(s): pass
        def predict_action_chunk(s, batch): return torch.zeros(1, 50, 7)
    ag2 = AsyncExecutor(Dummy2(), "skip", 4, 10, 50); hs = {}
    for t in range(12):
        ag2.select_action({"observation.state": torch.full((1, 8), float(t))}); hs[t] = tuple(float(h[0, 0]) for h in ag2.hist)
    check("L2h 执行器历史", hs[0] == (0.0, 0.0) and hs[1] == (0.0, 0.0) and hs[2] == (1.0, 0.0) and hs[10] == (9.0, 8.0), str(hs))
    ag2.reset(); ag2.select_action({"observation.state": torch.full((1, 8), 5.0)})
    check("L2h 执行器 reset 清历史", tuple(float(h[0, 0]) for h in ag2.hist) == (5.0, 5.0))
    print("ALL_PASS" if check.failed == 0 else f"FAILED {check.failed}")
    sys.exit(1 if check.failed else 0)


if __name__ == "__main__":
    main()
