"""M-A 异步执行时序（configs/eval_protocol.yaml 的 async 节）：Sync / NA / Skip。

用法：包住 SmolVLA 后直接交给 LeRobot 的 rollout()，预处理与环境步进和 lerobot-eval 完全一致。
时序：t = 0, k, 2k, ... 用 t 时刻观测发请求，t+Δ 换成新块；t=0 首块同步取得，从索引 0 执行。
      NA 从新块索引 0 开始；Skip 从索引 Δ 开始；Sync 即 Δ=0（推理期间物理暂停）。
队列耗尽：Δ<k 且 Δ+k<=H 时不会发生，由构造时断言保证（逐局计数恒为 0）。
生效边界：batch 内所有环境共用时间步；rollout() 不会重置已结束环境，其动作被丢弃。
"""
from torch import nn

METHODS = ("sync", "na", "skip")


class AsyncExecutor(nn.Module):
    def __init__(self, policy, method, delta, k, H, bank=None):
        super().__init__()
        assert method in METHODS, method
        assert 0 <= delta < k and delta + k <= H, f"Δ={delta} k={k} H={H}"
        assert method != "sync" or delta == 0, "sync 不接受 Δ"
        self.policy, self.method, self.delta, self.k, self.H, self.bank = policy, method, delta, k, H, bank
        self.config = getattr(policy, "config", None)
        # T1c 只读日志（--log-state）：None=关闭。开启时不消耗随机数、不改任何张量，只把状态拷到 CPU 列表。
        self.state_log = None   # 每个控制步的 observation.state[:, :8]（归一化空间）
        self.shat_log = None    # [(请求时刻 t, ŝ_{t+Δ} 或 None)]，由 fa_smolvla.bind_executor 写入
        self.hist = None   # L2h：请求时刻的 (s_{t-1}, s_{t-2})（归一化 (B,8)，回合开头截断复制）；其他方法不读取
        self.reset()

    def reset(self):
        self.policy.reset()
        self._prev, self.hist = [], None
        self.t, self.chunk, self.base, self.pending = 0, None, 0, None

    def in_flight(self):
        """下一步若是请求时刻（t>0），返回旧队列中确定会在 t..t+Δ-1 执行的动作 (B,Δ,A)；否则 None。"""
        t = self.t
        if t == 0 or t % self.k or not self.delta:
            return None
        return self.chunk[:, t - self.base : t - self.base + self.delta]

    def select_action(self, batch):
        t = self.t
        if "observation.state" in batch:   # 状态历史只做张量拷贝，不消耗随机数、不改任何输入
            cur = batch["observation.state"][:, :8].detach().clone()
            h1 = self._prev[-1] if self._prev else cur
            h2 = self._prev[-2] if len(self._prev) > 1 else h1
            self.hist = (h1, h2)
            self._prev = (self._prev + [cur])[-2:]
        if self.state_log is not None:
            self.state_log.append(batch["observation.state"][:, :8].detach().float().cpu().clone())
        if t % self.k == 0:
            if self.bank is not None:
                self.bank.set_time(t)   # 噪声只由请求时刻决定，与 Δ 和方法无关
            chunk = self.policy.predict_action_chunk(dict(batch))
            assert chunk.shape[1] >= self.H, f"动作块长 {chunk.shape[1]} < H={self.H}"
            if t == 0:
                self.chunk, self.base = chunk, 0
            else:
                self.pending = (t, chunk)
        if self.pending is not None and t == self.pending[0] + self.delta:
            request_t, self.chunk = self.pending
            # base = 新块索引 0 对应的控制步：NA 把它当作换入时刻，Skip 当作请求时刻
            self.base = request_t + (self.delta if self.method == "na" else 0)
            self.pending = None
        i = t - self.base
        assert 0 <= i < self.H, f"队列越界 t={t} i={i}"
        self.t += 1
        return self.chunk[:, i]
