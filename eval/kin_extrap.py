"""A2 运动学状态外推（VLASH 式，免训练）：请求时刻把观测里的末端状态推到 t+Δ。

做法：在途动作 a[t:t+Δ] 是旧队列里一定会执行的动作；位置按 p' = p + g_pos * Σa[:3] 积分，
姿态按 R' = exp(g_rot * a[3:6]) @ R 逐步左乘；夹爪两维保持当前值。图像仍是 t 时刻的。
增益：不用 OSC 标称值（0.05 m / 0.5 rad），实测标称值会把位移高估约 4.6 倍；
      g 由 lerobot/libero Spatial+Long 示范数据在 Δ=4 上做逐维一步最小二乘（configs/kin_gain.yaml）。
      这是用到了数据的标定（6 个标量），报告须写明。
用法：python eval/kin_extrap.py fit     # 写增益并打印各 Δ 的状态预测误差（需 data/act_cache）
"""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation as R

GAIN_FILE = "configs/kin_gain.yaml"


def integrate(state, actions, g_pos, g_rot):
    """state (B,8)：[pos, axis-angle, 夹爪2]；actions (B,Δ,7)：环境动作空间。返回外推后的 (B,8)。"""
    s = np.array(state, dtype=np.float64)
    a = np.clip(np.asarray(actions, dtype=np.float64), -1, 1)
    out = s.copy()
    out[:, :3] += a[:, :, :3].sum(1) * g_pos
    rot = R.from_rotvec(s[:, 3:6])
    for j in range(a.shape[1]):
        rot = R.from_rotvec(a[:, j, 3:6] * g_rot) * rot
    v = rot.as_rotvec()
    # 数据里的轴角模长可超过 π（quat 的 w<0 时），取与原向量最接近的等价表示，避免跳变
    n = np.linalg.norm(v, axis=1, keepdims=True)
    alt = v * (1 - 2 * np.pi / np.maximum(n, 1e-9))
    near = np.linalg.norm(v - s[:, 3:6], axis=1) <= np.linalg.norm(alt - s[:, 3:6], axis=1)
    out[:, 3:6] = np.where(near[:, None], v, alt)
    return out


class ExtrapPre:
    """包住策略的 preprocessor：只在请求时刻改 observation.state。"""

    def __init__(self, pre, post, executor):
        self.pre, self.post, self.ex = pre, post, executor
        g = yaml.safe_load(open(GAIN_FILE))
        self.g_pos, self.g_rot = np.array(g["pos"]), np.array(g["rot"])

    @property
    def steps(self):   # rollout 的 bind_relative_anchor 会读
        return getattr(self.pre, "steps", ())

    def reset(self):
        self.pre.reset()

    def __call__(self, obs):
        acts = self.ex.in_flight()
        if acts is not None:
            env_a = torch.stack([self.post(acts[:, j]) for j in range(acts.shape[1])], 1)
            s = obs["observation.state"]
            new = integrate(s.cpu().numpy(), env_a.cpu().numpy(), self.g_pos, self.g_rot)
            obs = {**obs, "observation.state": torch.from_numpy(new).to(s.device, s.dtype)}
        return self.pre(obs)


def fit():
    c = Path("data/act_cache")
    s, a, ep = np.load(c / "state.npy").astype(np.float64), np.load(c / "action.npy"), np.load(c / "episode.npy")

    def sample(D):
        i = np.flatnonzero(ep[:-D] == ep[D:])[::3]
        win = np.stack([a[i + j] for j in range(D)], 1)
        dr = (R.from_rotvec(s[i + D, 3:6]) * R.from_rotvec(s[i, 3:6]).inv()).as_rotvec()
        return i, win, dr

    i, win, dr = sample(4)
    sa = win.sum(1)
    gp = ((s[i + 4, :3] - s[i, :3]) * sa[:, :3]).sum(0) / (sa[:, :3] ** 2).sum(0)
    gr = (dr * sa[:, 3:6]).sum(0) / (sa[:, 3:6] ** 2).sum(0)
    Path(GAIN_FILE).write_text(yaml.safe_dump({"pos": gp.round(5).tolist(), "rot": gr.round(5).tolist(),
                                              "fit": "lerobot/libero Spatial+Long, delta=4, least squares"}))
    print("delta,method,pos_err_cm,rot_err_rad")
    for D in (2, 4, 8):
        i, win, _ = sample(D)
        for name, g_p, g_r in (("hold", 0, 0), ("nominal", 0.05, 0.5), ("fitted", gp, gr)):
            p = integrate(s[i], win, g_p, g_r)
            rot = (R.from_rotvec(s[i + D, 3:6]) * R.from_rotvec(p[:, 3:6]).inv()).magnitude()
            print(f"{D},{name},{100 * np.linalg.norm(p[:, :3] - s[i + D, :3], axis=1).mean():.3f},{rot.mean():.4f}")


if __name__ == "__main__":
    assert sys.argv[1:] == ["fit"]
    fit()
