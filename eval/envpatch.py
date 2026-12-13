"""显式指定初态号，并在环境 worker 进程内校验协议字段。

用途：LeRobot 的 local_vector_env 不开放属性读写，初态号原本只靠 reset 次数隐式推进；续跑跳批时会错位。
生效边界：只包装 LiberoEnv 的构造函数（lerobot 0.7.1 / sim/integrations/libero.py），不改库代码。
移除条件：LeRobot 支持按局指定 init_state_id 后删除。
"""
from contextlib import contextmanager
from functools import partial

from lerobot.sim.integrations import libero

import perturb


def _build(make, target, freq, wait, pert=None):
    env = make()
    base = env.unwrapped
    assert base.control_freq == freq, f"control_freq={base.control_freq} 协议={freq}"
    assert base.num_steps_wait == wait, f"num_steps_wait={base.num_steps_wait} 协议={wait}"
    original = base.reset

    def reset(*args, **kwargs):
        base.init_state_id = target
        out = original(*args, **kwargs)
        assert base.init_state_id == target + base._reset_stride, "reset 未按预期使用指定初态"
        return out

    base.reset = reset
    if pert is not None:
        perturb.hook(base, pert)
    return env


@contextmanager
def pinned_init_states(init, freq, wait, perts=None):
    """在此上下文内调用 make_env；init[i] 是第 i 个子环境的初态号，perts[i] 是其扰动种子（None=无扰动）。环境构造时即生效。"""
    original = libero.env_fns

    def patched(*args, **kwargs):
        suites = original(*args, **kwargs)
        for tasks in suites.values():
            for tid, fns in tasks.items():
                assert len(fns) == len(init), "批大小与初态列表不符"
                tasks[tid] = [partial(_build, fn, x, freq, wait, p) for fn, x, p in zip(fns, init, perts or [None] * len(init))]
        return suites

    libero.env_fns = patched
    try:
        yield
    finally:
        libero.env_fns = original
