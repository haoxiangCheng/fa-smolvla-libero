"""Stage C 离线闸门（plan_v2 §4.4）：L2a/L2h 状态头在留出验证回合上的 t+Δ 位置误差，对照“保持当前”“运动学外推”。
L2h 需 s_{t-1}、s_{t-2}（回合开头截断复制，与训练一致）。用法：python eval/state_head_err_c.py checkpoints/T2/C_L2a checkpoints/T2/C_L2h
写 results/T2/C_state_head_err.csv。闸门：L2h 的 Δ=4 位置误差 < 运动学外推。"""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, "train"); sys.path.insert(0, "eval")
import fa_smolvla as fa
from kin_extrap import GAIN_FILE, integrate
from state_head_err import errors
from train_fa_smolvla import build_policy, norm_stats

C = Path("data/act_cache")


def main():
    s = np.load(C / "state.npy").astype(np.float64); a = np.load(C / "action.npy").astype(np.float64); ep = np.load(C / "episode.npy")
    eps = np.unique(ep)
    is_val = np.isin(ep, np.random.default_rng(0).choice(eps, max(1, int(len(eps) * 0.05)), replace=False))
    first = {}
    for i in range(len(ep) - 1, -1, -1):
        first[int(ep[i])] = i
    f0 = np.array([first[int(e)] for e in ep])
    _, pre, _, _ = build_policy(); step = norm_stats(pre)
    st = {k: {n: np.asarray(torch.as_tensor(v).cpu(), dtype=np.float64) for n, v in step.stats[k].items() if n in ("mean", "std")} for k in ("observation.state", "action")}
    sm, ss = st["observation.state"]["mean"], st["observation.state"]["std"]; am, as_ = st["action"]["mean"], st["action"]["std"]
    g = yaml.safe_load(open(GAIN_FILE)); rows = ["delta,method,n,pos_err_cm,rot_err_rad"]
    nz = lambda x: torch.from_numpy((x - sm) / (ss + 1e-8)).float()
    for D in (2, 4, 8):
        i = np.flatnonzero(is_val[:-D] & (ep[:-D] == ep[D:])); true = s[i + D]
        win = np.stack([a[i + j] for j in range(D)], 1)
        for name, pred in (("hold", s[i]), ("kinematic", integrate(s[i], win, np.array(g["pos"]), np.array(g["rot"])))):
            p, r = errors(pred, true); rows.append(f"{D},{name},{len(i)},{p:.3f},{r:.4f}")
        prefix = torch.zeros(len(i), fa.DMAX, fa.A_DIM); prefix[:, :D] = torch.from_numpy((win - am) / (as_ + 1e-8)).float()
        h1, h2 = nz(s[np.maximum(i - 1, f0[i])]), nz(s[np.maximum(i - 2, f0[i])])
        for d in sys.argv[1:]:
            ck = torch.load(Path(d) / "final.pt", map_location="cpu", weights_only=False)
            ad = fa.FAAdapter(ck["mode"], 8, 32)
            ad.head.load_state_dict({k.split("fa.head.")[1]: v.float() for k, v in ck["params"].items() if "fa.head." in k})
            with torch.no_grad():
                out = ad.eval().predict_state(nz(s[i]), prefix, torch.full((len(i),), D, dtype=torch.long), (h1, h2) if ck["mode"] == "L2h" else None).numpy()
            p, r = errors(out * (ss + 1e-8) + sm, true); rows.append(f"{D},{Path(d).name},{len(i)},{p:.3f},{r:.4f}")
    Path("results/T2").mkdir(parents=True, exist_ok=True)
    Path("results/T2/C_state_head_err.csv").write_text("\n".join(rows) + "\n", encoding="utf-8"); print("\n".join(rows))


if __name__ == "__main__":
    main()
