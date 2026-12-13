"""流匹配初始噪声按 (suite, task, init, seed, 请求时刻 t) 确定性生成。

用途：各方法逐局配对时共享噪声流，不受批大小、批内位置和前面批次结束步数影响；
      Sync / NA / Skip / Ours 在同一请求时刻拿到同一份噪声（Δ=0 一致性自检依赖这一点）。
生效边界：只替换 SmolVLA 的 policy.model.sample_noise；没有该入口的策略（如 ACT）不受影响。
用法：bank = NoiseBank(policy)；每个 rollout 前 bank.start(keys)；其后每次采样自动按调用序号推进 t。
      异步执行器可直接用 bank.set_time(t) 显式指定请求时刻。
"""
import hashlib

import torch


class NoiseBank:
    def __init__(self, policy, stride):
        self.keys, self.t, self.stride, self.calls = None, 0, stride, 0
        self.active = hasattr(getattr(policy, "model", None), "sample_noise")
        if self.active:
            policy.model.sample_noise = self.sample

    def start(self, keys):
        """keys：长度等于 batch 的列表，元素为 (suite, task_id, init_state, seed)。"""
        self.keys, self.t, self.calls = list(keys), 0, 0

    def set_time(self, t):
        self.t = t

    def sample(self, shape, device):
        assert self.keys is not None and shape[0] == len(self.keys), f"噪声键与 batch 不符：{shape}"
        rows = []
        for key in self.keys:
            digest = hashlib.sha256("|".join(map(str, (*key, self.t))).encode()).digest()
            g = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") % (2**63))
            rows.append(torch.randn(tuple(shape[1:]), generator=g))
        self.t += self.stride
        self.calls += 1
        return torch.stack(rows).to(device)
