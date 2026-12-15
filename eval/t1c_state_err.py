"""T1c：部署输入下的 t+Δ 状态预测误差（CPU）。

对 --log-state 部署日志（results/T1/state_L2_s1000_libero_{spatial,10}）里的每个请求时刻 t（Δ=4），
比较三种 s_{t+Δ} 预测：
  ① hold     保持当前归一化状态 s_t；
  ② kinematic 用动作 a[t:t+Δ]（日志 actions npz）与 configs/kin_gain.yaml 的增益外推；
  ③ fa_L2_s1000  L2 头输出 shat（npz 的 shat）。
真值 = 同一局实测 state[t+Δ]；state/shat 用预处理器 normalizer 的 observation.state
mean/std 反归一化。位置误差 cm、姿态误差 rad（与 eval/state_head_err.py 同口径）。
对齐：state[t] 是 select_action 在控制步 t 记录的 observation.state[:8]（执行 a_t 之前），
故 s_{t+Δ} 取 state[t+Δ]。t=0 首请求没有在途动作（头以 Δ=0 调用），不纳入 Δ=4 比较；
t+Δ >= steps（越过回合末）的请求-局剔除并计数。
按局先平均、再跨局平均；按局自助 10000 次给 95% 区间。
用法（项目根，CPU）：.env/bin/python eval/t1c_state_err.py
输出：results/T1/t1c_state_err.txt
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
from kin_extrap import GAIN_FILE, integrate  # noqa: E402

P = yaml.safe_load(open(ROOT / "configs/eval_protocol.yaml", encoding="utf-8"))
DELTA = 4
SUITES = ("libero_spatial", "libero_10")
METHODS = ("hold", "kinematic", "fa_L2_s1000")
NBOOT, BOOT_SEED = 10000, 0
OUT = ROOT / "results/T1/t1c_state_err.txt"


def load_norm_stats():
    """observation.state 的 mean/std：与 eval/state_head_err.py 的 norm_stats(pre) 同源
    （policy_preprocessor.json 里 normalizer_processor 的 state_file）。"""
    from huggingface_hub import snapshot_download
    pc = P["policy"]["main"]
    snap = Path(snapshot_download(pc["repo"], revision=pc["revision"], local_files_only=True))
    cfg = json.load(open(snap / "policy_preprocessor.json", encoding="utf-8"))
    norm = [s for s in cfg["steps"] if s.get("registry_name") == "normalizer_processor"]
    assert len(norm) == 1, norm
    st = load_file(str(snap / norm[0]["state_file"]))
    sm = st["observation.state.mean"].astype(np.float64)
    ss = st["observation.state.std"].astype(np.float64)
    assert sm.shape == ss.shape == (8,)
    return sm, ss


def errors(pred, true):
    """位置 cm / 姿态 rad；与 eval/state_head_err.py 的 errors 相同。"""
    pos = 100 * np.linalg.norm(pred[:, :3] - true[:, :3], axis=1)
    rot = (R.from_rotvec(true[:, 3:6]) * R.from_rotvec(pred[:, 3:6]).inv()).magnitude()
    return pos, rot


def episode_ci(x):
    """x: 每局均值 (E,)；按局重采样 NBOOT 次的均值分布 2.5/97.5 分位。"""
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(x), size=(NBOOT, len(x)))
    means = x[idx].mean(1)
    return np.percentile(means, [2.5, 97.5])


def load_suite(suite, sm, ss):
    base = ROOT / "results/T1" / f"state_L2_s1000_{suite}"
    cfg = yaml.safe_load(open(base / "config.yaml", encoding="utf-8"))
    assert cfg["delta"] == DELTA and cfg["n_envs"] == 10 and len(cfg["seeds"]) == 1
    seed = int(cfg["seeds"][0])
    with open(base / "episodes.csv", encoding="utf-8") as f:
        csv_steps = {(int(r["task_id"]), int(r["seed"]), int(r["init_state"])): int(r["steps"])
                     for r in csv.DictReader(f) if r["suite"] == suite}
    gain = yaml.safe_load(open(ROOT / GAIN_FILE, encoding="utf-8"))
    g_pos, g_rot = np.array(gain["pos"]), np.array(gain["rot"])
    acc = {m: {"pos": {}, "rot": {}} for m in METHODS}
    n_req = 0
    n_t0 = 0
    n_tail = 0
    key_note = None
    for f in sorted((base / "states").glob("t*_s1000_i*.npz")):
        tid = int(f.name[1:].split("_")[0])
        d = np.load(f)
        ac = np.load(base / "actions" / f.name)
        if key_note is None:
            key_note = ((f.name, {k: (d[k].shape, str(d[k].dtype)) for k in d.files},
                         {k: (ac[k].shape, str(ac[k].dtype)) for k in ac.files}))
        assert d["state"].shape[2] == 8 and d["shat"].shape[2] == 8
        assert d["shat"].shape[1] == d["state"].shape[1]
        assert len(d["req_t"]) == d["shat"].shape[0]
        assert int(d["req_t"][0]) == 0
        assert np.all(np.diff(d["req_t"]) == P["async"]["k"]), d["req_t"]
        assert np.array_equal(d["init"], ac["init"])
        steps = ac["steps"]
        B = d["state"].shape[1]
        assert len(steps) == B == len(d["init"])
        assert d["state"].shape[0] == steps.max(), (f.name, d["state"].shape[0], steps.max())
        for b, ini in enumerate(ac["init"]):
            assert csv_steps[(tid, seed, int(ini))] == int(steps[b]), (tid, ini)
        raw = d["state"].astype(np.float64) * ss + sm
        shat = d["shat"].astype(np.float64) * ss + sm
        acts = ac["action"].astype(np.float64)
        n_t0 += B
        for r, t in enumerate(d["req_t"]):
            t = int(t)
            if t == 0:
                continue
            ok = np.flatnonzero(t + DELTA < steps)
            n_tail += B - len(ok)
            if not len(ok):
                continue
            true = raw[t + DELTA, ok]
            preds = {"hold": raw[t, ok],
                     "kinematic": integrate(raw[t, ok], acts[ok, t:t + DELTA], g_pos, g_rot),
                     "fa_L2_s1000": shat[r, ok]}
            for m, pred in preds.items():
                pos, rot = errors(pred, true)
                for j, b in enumerate(ok):
                    acc[m]["pos"].setdefault((tid, int(b)), []).append(pos[j])
                    acc[m]["rot"].setdefault((tid, int(b)), []).append(rot[j])
            n_req += len(ok)
    stats = {}
    for m in METHODS:
        for kind in ("pos", "rot"):
            ep = np.array([np.mean(v) for v in acc[m][kind].values()])
            assert len(ep) == len(acc[m][kind])
            lo, hi = episode_ci(ep)
            stats[(m, kind)] = (ep.mean(), lo, hi, len(ep))
    empty_ep = 100 - stats[("hold", "pos")][3]
    return stats, n_req, n_t0, n_tail, empty_ep, key_note


def main():
    sm, ss = load_norm_stats()
    lines = [
        "T1c 部署输入下的 t+Δ 状态预测误差（Δ=4，CPU；L2 s1000，Skip，init 0-9，seed 1000）",
        "",
        "[0] 输入确认（numpy 打印，每个套件首个文件；其余文件经脚本断言同构）",
    ]
    # 反归一化统计在读取数据前先确认，写进表头
    lines.append("state mean = " + np.array2string(sm, precision=8, separator=", "))
    lines.append("state std  = " + np.array2string(ss, precision=8, separator=", "))
    lines.append("来源 policy_preprocessor.json -> normalizer_processor -> state_file；"
                 "与 state_head_err.py 的 norm_stats 同源（已实机核对一致）")
    outputs = {}
    for suite in SUITES:
        stats, n_req, n_t0, n_tail, empty_ep, key_note = load_suite(suite, sm, ss)
        name, ks, ka = key_note
        lines += ["", f"[{suite}] {name}",
                  "  state keys: " + "; ".join(f"{k}={v[0]} {v[1]}" for k, v in ks.items()),
                  "  actions keys: " + "; ".join(f"{k}={v[0]} {v[1]}" for k, v in ka.items()),
                  "  各文件断言：state (T,B,8)，shat (R,B,8)，B=10，T=max(steps)，req_t=0,10,..., "
                  "R=len(req_t)，init/steps 与 actions、episodes.csv 一致"]
        outputs[suite] = (stats, n_req, n_t0, n_tail, empty_ep)
    lines += [
        "",
        "[对齐] state[t] = select_action 在控制步 t 记录的 observation.state[:8]（执行 a_t 前）；",
        "  真值 = state[t+4]；hold=s_t，kinematic=integrate(s_t, a[t:t+4], kin_gain)，head=shat[r]。",
        "  state/shat 用同一 mean/std 反归一化；位置=100*||Δp|| cm；姿态=|R_true R_pred^-1| rad（同 state_head_err.py）。",
        "  剔除：t=0（无在途动作，头按 Δ=0 调用）与 t+4>=steps（越过回合末）。按局平均后跨局平均；",
        "  区间=按局自助 10000 次（seed=0）的 2.5/97.5 分位。",
        "",
        "[表] 两套件（请求×局；n_ep=有有效请求的局数）",
    ]
    for suite in SUITES:
        stats, n_req, n_t0, n_tail, empty_ep = outputs[suite]
        lines += ["", f"suite={suite}",
                  "method,n_req,n_ep,pos_err_cm,pos_lo,pos_hi,rot_err_rad,rot_lo,rot_hi"]
        for m in METHODS:
            p, plo, phi, nep = stats[(m, "pos")]
            r, rlo, rhi, _ = stats[(m, "rot")]
            lines.append(f"{m},{n_req},{nep},{p:.3f},{plo:.3f},{phi:.3f},{r:.4f},{rlo:.4f},{rhi:.4f}")
        lines.append(f"剔除计数：t0={n_t0}，回合末={n_tail}，无有效请求局={empty_ep}")
    # 与 state_head_err.csv 并排
    csv4 = {}
    with open(ROOT / "results/S3/state_head_err.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["delta"]) == 4:
                csv4[row["method"]] = (float(row["pos_err_cm"]), float(row["rot_err_rad"]), int(row["n"]))
    lines += ["", "[并排] state_head_err.csv（示范验证集 Δ=4, n=6905）：T1c 部署日志 vs 示范输入",
              "suite,method,t1c_pos_cm,t1c_rot_rad,csv_pos_cm,csv_rot_rad"]
    for suite in SUITES:
        stats = outputs[suite][0]
        for m in METHODS:
            p = stats[(m, "pos")][0]
            r = stats[(m, "rot")][0]
            cp, cr, _ = csv4[m]
            lines.append(f"{suite},{m},{p:.3f},{r:.4f},{cp:.3f},{cr:.4f}")
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()