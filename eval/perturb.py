"""PERT 条件：自写的场景扰动（LIBERO-Plus/PRO 的资产本地未安装，不使用）。

四类同时施加：光照（位置、强度）、背景/桌面色调（材质 rgba）、主视角相机微扰、物体初始平面位置扩幅。
每局参数只由扰动种子决定（dev 0-99，test 100-199），各方法逐局配对时一致。
生效边界：在 LiberoEnv 的 set_init_state 之后、静置步之前改 MuJoCo model/qpos；依赖 hard_reset=True
（每次 reset 重建 model，改动不累积）。移除条件：改用公开扰动库时删除。
"""
import hashlib

import mujoco
import numpy as np

# 幅度只允许在 dev 上调整；冻结 protocol-v1 后不再改
AMP = {"light_pos_m": 0.5, "light_scale": (0.5, 1.3), "tint": (0.6, 1.0), "cam_pos_m": 0.02,
       "cam_rot_deg": 3.0, "obj_xy_m": 0.02}
BG_KEYS = ("table", "floor", "wall")


def pert_seed(split, suite, task_id, init, seed):
    h = hashlib.sha256(f"{suite}|{task_id}|{init}|{seed}".encode()).digest()
    return {"dev": 0, "test": 100}[split] + int.from_bytes(h[:4], "little") % 100


def _depths(sim):
    """{(根body1, 根body2): 最大穿插深度}；贴着但未穿插的记 0。"""
    m, d, out = sim.model, sim.data._data, {}
    for i in range(d.ncon):
        c = d.contact[i]
        k = tuple(sorted(int(m.body_rootid[m.geom_bodyid[g]]) for g in (c.geom1, c.geom2)))
        out[k] = max(out.get(k, 0.0), -float(c.dist))
    return out


def shift_objects(sim, rng):
    """可移动物体的平面位置扩幅。接触或叠放的物体同组共用一个偏移（否则支撑关系被破坏）；
    偏移若带来新的穿插（静置时会把物体弹飞，改变任务语义）就重抽，20 次都不行则该组不动。
    返回 (移动的物体数, 未能移动的物体数)。"""
    m, d = sim.model, sim.data
    sim.forward()
    base = _depths(sim)
    objs = {int(m.body_rootid[m.jnt_bodyid[j]]): int(m.jnt_qposadr[j]) for j in range(m.njnt) if m.jnt_type[j] == 0}
    group = {b: b for b in objs}

    def find(b):
        while group[b] != b:
            b = group[b]
        return b

    for x in objs:
        for y in objs:
            if x < y:
                p, q = d.qpos[objs[x]:objs[x] + 3], d.qpos[objs[y]:objs[y] + 3]
                stacked = np.linalg.norm(p[:2] - q[:2]) < 0.06 and abs(p[2] - q[2]) > 0.008
                if (x, y) in base or stacked:
                    group[find(x)] = find(y)
    moved = stuck = 0
    for root in sorted({find(b) for b in objs}):
        members = [b for b in objs if find(b) == root]
        old = {b: d.qpos[objs[b]:objs[b] + 2].copy() for b in members}
        for _ in range(20):
            off = rng.uniform(-AMP["obj_xy_m"], AMP["obj_xy_m"], 2)
            for b in members:
                d.qpos[objs[b]:objs[b] + 2] = old[b] + off
            sim.forward()
            bad = any(depth > base.get(k, 0.0) + 0.001 for k, depth in _depths(sim).items()
                      if (k[0] in members) != (k[1] in members))
            if not bad:
                moved += len(members)
                break
        else:
            for b in members:
                d.qpos[objs[b]:objs[b] + 2] = old[b]
            stuck += len(members)
    return moved, stuck


def apply(sim, seed):
    """原地扰动已加载初态的仿真。返回实际改动计数（供检查）。"""
    rng = np.random.default_rng(seed)
    m, d = sim.model, sim.data
    m.light_pos[:] += rng.uniform(-AMP["light_pos_m"], AMP["light_pos_m"], m.light_pos.shape)
    scale = rng.uniform(*AMP["light_scale"])
    m.light_diffuse[:] = np.clip(m.light_diffuse * scale, 0, 1)
    tint = rng.uniform(*AMP["tint"], 3)
    n_mat = 0
    for i in range(m.nmat):
        name = mujoco.mj_id2name(m._model, mujoco.mjtObj.mjOBJ_MATERIAL, i) or ""
        if any(k in name.lower() for k in BG_KEYS):
            m.mat_rgba[i, :3] *= tint
            n_mat += 1
    c = m.camera_name2id("agentview")
    m.cam_pos[c] += rng.uniform(-AMP["cam_pos_m"], AMP["cam_pos_m"], 3)
    half = np.radians(rng.uniform(-AMP["cam_rot_deg"], AMP["cam_rot_deg"], 3)) / 2
    w, x, y, z = m.cam_quat[c]
    bx, by, bz = half
    q = np.array([w - x * bx - y * by - z * bz, x + w * bx + y * bz - z * by,
                  y + w * by + z * bx - x * bz, z + w * bz + x * by - y * bx])
    m.cam_quat[c] = q / np.linalg.norm(q)
    n_obj, n_stuck = shift_objects(sim, rng)
    sim.forward()
    return {"materials": n_mat, "objects": n_obj, "unshifted": n_stuck}


def hook(base, seed):
    """base: LiberoEnv。包住它的 set_init_state，使扰动发生在静置步之前。"""
    ensure = base._ensure_env

    def patched():
        fresh = base._env is None
        ensure()
        if not fresh:
            return
        assert base.hard_reset, "扰动依赖 hard_reset=True"
        env = base._env
        original = env.set_init_state

        def set_init_state(state):
            original(state)
            apply(env.sim, seed)
            env.env._update_observables(force=True)
            return env.env._get_observations()

        env.set_init_state = set_init_state

    base._ensure_env = patched
