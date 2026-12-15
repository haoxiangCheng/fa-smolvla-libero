"""FA-SmolVLA（S3：L0/L1/L2）——在 lerobot 0.7.1 的 SmolVLA 上加在途动作条件化与前瞻状态头。

自主改进部分（非 LeRobot 原有功能），以猴补丁方式挂到已加载的 SmolVLAPolicy 上，不改 site-packages：
  L0：不改结构，只做等数据、等步数的继续训练（Skip 部署），用来扣除“多训练一次”的增益。
  L1：在途动作条件化。动作块从请求时刻 t 开始，前 Δ 个位置是确定会执行的在途动作：
      训练时这些位置不加噪（模型时间取干净端 0）、不计损失；推理时每个去噪步都钉住它们
      （lerobot flow_matching 的 prefix_mask / hard_prefix，即训练期 RTC，arXiv:2512.05964）。
      另加 Δ 嵌入（零初始化）到全部动作 token；embed_suffix 改为接受逐 token 时间。
      部署走 Skip 时序：块索引 Δ 恰好对应换入时刻 t+Δ。
  L2：L1 + 前瞻状态头。MLP 读 (s_t, 在途动作, Δ) 预测 s_{t+Δ}（残差形式 ŝ = s_t + head(...)），
      用 ŝ 替换前缀里的 state token（与 VLASH 喂未来状态同义，但由学习得到）；用示范数据的真实 s_{t+Δ}
      监督（归一化空间 MSE）。头最后一层零初始化，故初始时 ŝ = s_t，与底座/L1 等价（单测检查）。
      不另加第二个 state token：实测会改变 VLM 前缀，破坏零初始化等价，也使 L2−L1 混入结构差异。
训练只更新动作专家与投影层（SmolVLA 默认 train_expert_only，VLM 与视觉编码器冻结），未用 LoRA：
环境无 peft，且三种方法同一更新范围、同一预算，对照关系不变（报告写明与 plan §3 的差异）。
零初始化保证 L1/L2 在第 0 步、Δ=0 时与底座输出一致（单测检查）。
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from lerobot.policies.common.flow_matching import FlowConvention, euler_integrate, make_flow_matching_inputs
from lerobot.policies.smolvla.modeling_smolvla import create_sinusoidal_pos_embedding

MODES = ("L0", "L1", "L2", "L2h")   # L2h（plan_v2 §4.4）：状态头另读 s_{t-1}、s_{t-2}（速度信息）；L2 即 L2a
HEAD_MODES, DELTA_MODES = ("L2", "L2h"), ("L1", "L2", "L2h")
HIST_SCALE = 10.0   # L2h：差分 (s_t - s_{t-k}) 在归一化空间很小，固定放大 10 倍再喂头（常数，无参数）
DMAX = 8          # 训练时 Δ ~ U{0..DMAX}；协议 Δ ∈ {0,2,4,8}
A_DIM, S_DIM = 7, 8


class FAAdapter(nn.Module):
    def __init__(self, mode, expert_hidden, max_state_dim):
        super().__init__()
        assert mode in MODES
        self.mode, self.max_state_dim = mode, max_state_dim
        if mode in DELTA_MODES:
            self.delta_emb = nn.Embedding(DMAX + 1, expert_hidden)
            nn.init.zeros_(self.delta_emb.weight)
        if mode in HEAD_MODES:
            n_hist = 2 * S_DIM if mode == "L2h" else 0
            self.head = nn.Sequential(nn.Linear(S_DIM + DMAX * A_DIM + DMAX + 1 + n_hist, 256), nn.SiLU(),
                                      nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, S_DIM))
            nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)

    def predict_state(self, s, prefix, delta, hist=None):
        """s:(B,8) 归一化状态；prefix:(B,DMAX,7) 归一化在途动作（Δ 之后为 0）；delta:(B,) long。返回 ŝ_{t+Δ}。
        L2h：hist=(s_{t-1}, s_{t-2})，各 (B,8) 归一化；回合开头已截断复制。hist 为 None 时按“无运动”（=s）处理。"""
        parts = [s, prefix.flatten(1), F.one_hot(delta, DMAX + 1).to(s.dtype)]
        if self.mode == "L2h":
            h1, h2 = (s, s) if hist is None else (h.to(s.dtype) for h in hist)
            parts += [(s - h1) * HIST_SCALE, (s - h2) * HIST_SCALE]
        x = torch.cat(parts, dim=1)
        return s + self.head(x)


def _pad_state(s, n):
    return F.pad(s, (0, n - s.shape[-1]))


def attach(policy, mode):
    """把 FA 补丁挂到 SmolVLAPolicy 上，返回 adapter（已注册为 policy.model.fa 子模块）。"""
    m = policy.model
    adapter = FAAdapter(mode, m.vlm_with_expert.expert_hidden_size, m.config.max_state_dim)
    adapter.to(next(m.parameters()).device)
    m.fa = adapter
    m._fa_hist = None  # 推理：L2h 的 (s_{t-1}, s_{t-2})，各 (B,8) 归一化，由 bind_executor 在每次请求前写入
    m._fa_ctx = None   # 推理：(prefix (B,Δ,7) 归一化, Δ int, s (B,8) 归一化)；None 表示无在途动作
    orig_embed_suffix = m.embed_suffix

    def embed_suffix(noisy_actions, timestep):
        if mode == "L0":
            return orig_embed_suffix(noisy_actions, timestep)
        cfg, H = m.config, m.vlm_with_expert.expert_hidden_size
        action_emb = m.action_in_proj(noisy_actions)
        B, T = action_emb.shape[:2]
        tt = timestep if timestep.ndim == 2 else timestep[:, None].expand(B, T)
        time_emb = create_sinusoidal_pos_embedding(tt.reshape(-1), H, cfg.min_period, cfg.max_period,
                                                   device=action_emb.device).view(B, T, H).type(action_emb.dtype)
        x = m.action_time_mlp_out(F.silu(m.action_time_mlp_in(torch.cat([action_emb, time_emb], dim=2))))
        x = x + adapter.delta_emb(m._fa_delta)[:, None, :].to(x.dtype)
        pad = torch.ones(B, T, dtype=torch.bool, device=x.device)
        att = torch.ones(B, cfg.chunk_size, dtype=x.dtype, device=x.device)
        return x, pad, att

    m.embed_suffix = embed_suffix

    def state_tokens(state, prefix, delta, hist=None):
        """state:(B,32) 已补零；L2/L2h 用 ŝ_{t+Δ} 替换 state token。返回 (state_in, ŝ 或 None)。"""
        if mode not in HEAD_MODES:
            return state, None
        s_hat = adapter.predict_state(state[:, :S_DIM].float(), prefix.float(), delta, hist)
        return _pad_state(s_hat, state.shape[-1]).to(state.dtype), s_hat

    def fa_forward(images, img_masks, lang_tokens, lang_masks, state, actions, delta, s_future=None, s_mask=None, hist=None):
        """训练前向。actions:(B,50,32) 归一化补零；delta:(B,) long。返回 (逐元素流匹配损失, 前缀掩码, 状态头损失)。"""
        B, T = actions.shape[:2]
        ar = torch.arange(T, device=actions.device)
        pmask = (ar[None] < delta[:, None]) if mode != "L0" else torch.zeros(B, T, dtype=torch.bool, device=actions.device)
        noise = m.sample_noise(actions.shape, actions.device)
        time = m.sample_time(B, actions.device)
        x_t, u_t, mt = make_flow_matching_inputs(actions, noise, time, convention=FlowConvention.NOISE_AT_ONE,
                                                 prefix_mask=pmask if mode != "L0" else None)
        prefix = torch.where(pmask[:, :DMAX, None], actions[:, :DMAX, :A_DIM], 0.0)
        st, s_hat = state_tokens(state, prefix, delta, hist)
        m._fa_delta = delta
        pe, pp, pa = m.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=st)
        se, sp, sa = m.embed_suffix(x_t, mt)
        from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
        pad = torch.cat([pp, sp], 1); att = torch.cat([pa, sa], 1)
        (_, out), _ = m.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad, att),
                                                position_ids=torch.cumsum(pad, 1) - 1, past_key_values=None,
                                                inputs_embeds=[pe, se], use_cache=False)
        v_t = m.action_out_proj(out[:, -m.config.chunk_size:].to(torch.float32))
        losses = F.mse_loss(u_t, v_t, reduction="none")
        if s_hat is None:
            head_loss = None
        elif s_mask is None:   # v1 行为
            head_loss = F.mse_loss(s_hat, s_future)
        else:   # I1：只对 i+Δ≤回合末 的样本算（s_mask:(B,) bool），全为假时为 0
            per = ((s_hat - s_future) ** 2).mean(-1); mf = s_mask.to(per.dtype)
            head_loss = (per * mf).sum() / mf.sum().clamp_min(1)
        return losses, pmask, head_loss

    m.fa_forward = fa_forward

    def sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise=None, **kw):
        B, dev = state.shape[0], state.device
        shape = (B, m.config.chunk_size, m.config.max_action_dim)
        noise = m.sample_noise(shape, dev) if noise is None else noise.to(device=dev, dtype=torch.float32)
        ctx = m._fa_ctx
        d = 0 if (ctx is None or mode == "L0") else ctx[1]
        delta = torch.full((B,), d, dtype=torch.long, device=dev)
        prefix = torch.zeros(B, DMAX, A_DIM, device=dev)
        hard, hmask = None, None
        if d:
            prefix[:, :d] = ctx[0].to(dev, torch.float32)
            hard = torch.zeros(shape, device=dev); hard[:, :d, :A_DIM] = prefix[:, :d]
            hmask = torch.zeros(shape, dtype=torch.bool, device=dev); hmask[:, :d] = True
        st, s_hat = state_tokens(state, prefix, delta, getattr(m, "_fa_hist", None))
        m._fa_last_shat = s_hat
        m._fa_delta = delta
        from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
        pe, pp, pa = m.embed_prefix(images, img_masks, lang_tokens, lang_masks, state=st)
        _, kv = m.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pp, pa),
                                          position_ids=torch.cumsum(pp, 1) - 1, past_key_values=None,
                                          inputs_embeds=[pe, None], use_cache=m.config.use_cache)
        return euler_integrate(lambda x, t: m.denoise_step(x_t=x, prefix_pad_masks=pp, past_key_values=kv, timestep=t),
                               noise, m.config.num_steps, hard_prefix=hard, hard_prefix_mask=hmask)

    m.sample_actions = sample_actions
    return adapter


def bind_executor(policy, agent):
    """推理：每次请求前从 M-A 执行器取在途动作（归一化空间，(B,Δ,7)）与 Δ，写入上下文。"""
    orig = policy.predict_action_chunk

    def predict_action_chunk(batch, **kw):
        fl = agent.in_flight()
        policy.model._fa_ctx = None if fl is None else (fl[..., :A_DIM], fl.shape[1])
        policy.model._fa_hist = getattr(agent, "hist", None)
        out = orig(batch, **kw)
        if getattr(agent, "shat_log", None) is not None:   # T1c 只读日志，不改 out
            sh = getattr(policy.model, "_fa_last_shat", None)
            agent.shat_log.append((agent.t, None if sh is None else sh.detach().float().cpu().clone()))
        return out

    policy.predict_action_chunk = predict_action_chunk


def trainable_state(policy):
    return {k: v.detach().cpu() for k, v in policy.model.named_parameters() if v.requires_grad}


def load_ckpt(policy, path):
    """评测加载：先 attach 对应 mode，再覆盖训练过的参数。返回 ckpt 元数据。"""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    attach(policy, ck["mode"])
    missing = set(ck["params"]) - {k for k, _ in policy.model.named_parameters()}
    assert not missing, f"ckpt 里有模型没有的参数：{sorted(missing)[:5]}"
    sd = dict(policy.model.named_parameters())
    with torch.no_grad():
        for k, v in ck["params"].items():
            sd[k].copy_(v.to(sd[k].device, sd[k].dtype))
    return ck
