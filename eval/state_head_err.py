"""L2 前瞻状态头的 t+Δ 状态预测误差，与“保持当前状态”“运动学外推(A2 拟合增益)”对照。

只用训练时按回合留出的 5% 验证回合（与 train/train_fa_smolvla.py 同一划分，三种方法一致）。
用法（项目根）：python eval/state_head_err.py   # 写 results/S3/state_head_err.csv
"""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, "train")
sys.path.insert(0, "eval")
import fa_smolvla as fa
from kin_extrap import GAIN_FILE, integrate
from train_fa_smolvla import build_policy, norm_stats

C = Path("data/act_cache")


def errors(pred, true):
    pos = 100 * np.linalg.norm(pred[:, :3] - true[:, :3], axis=1)
    rot = (R.from_rotvec(true[:, 3:6]) * R.from_rotvec(pred[:, 3:6]).inv()).magnitude()
    return pos.mean(), rot.mean()


def main():
    s = np.load(C / "state.npy").astype(np.float64)
    a = np.load(C / "action.npy").astype(np.float64)
    ep = np.load(C / "episode.npy")
    eps = np.unique(ep)
    val_eps = np.random.default_rng(0).choice(eps, max(1, int(len(eps) * 0.05)), replace=False)
    is_val = np.isin(ep, val_eps)

    _, pre, _, cfg = build_policy()
    step = norm_stats(pre)
    modes = {str(k).split(".")[-1]: str(getattr(v, "value", v)) for k, v in step.norm_map.items()}
    assert modes["STATE"] == "MEAN_STD" and modes["ACTION"] == "MEAN_STD", modes
    stat = {k: {n: np.asarray(torch.as_tensor(v).cpu(), dtype=np.float64) for n, v in step.stats[k].items()
                if n in ("mean", "std")} for k in ("observation.state", "action")}
    sm, ss = stat["observation.state"]["mean"], stat["observation.state"]["std"]
    am, as_ = stat["action"]["mean"], stat["action"]["std"]

    heads = {}
    for d in sorted(Path("checkpoints").glob("fa_L2_s*")):
        ck = torch.load(d / "final.pt", map_location="cpu", weights_only=False)
        ad = fa.FAAdapter("L2", 8, 32)   # hidden 只影响 delta_emb，这里只用状态头
        head = {k.split("fa.head.")[1]: v.float() for k, v in ck["params"].items() if "fa.head." in k}
        ad.head.load_state_dict(head)
        heads[d.name] = ad.eval()
    assert len(heads) == 3, list(heads)

    g = yaml.safe_load(open(GAIN_FILE))
    rows = ["delta,method,n,pos_err_cm,rot_err_rad"]
    for D in (2, 4, 8):
        i = np.flatnonzero(is_val[:-D] & (ep[:-D] == ep[D:]))
        win = np.stack([a[i + j] for j in range(D)], 1)
        true = s[i + D]
        for name, pred in (("hold", s[i]), ("kinematic", integrate(s[i], win, np.array(g["pos"]), np.array(g["rot"])))):
            p, r = errors(pred, true)
            rows.append(f"{D},{name},{len(i)},{p:.3f},{r:.4f}")
        sn = torch.from_numpy((s[i] - sm) / (ss + 1e-8)).float()
        prefix = torch.zeros(len(i), fa.DMAX, fa.A_DIM)
        prefix[:, :D] = torch.from_numpy((win - am) / (as_ + 1e-8)).float()
        per_seed = []
        for name, ad in heads.items():
            with torch.no_grad():
                out = ad.predict_state(sn, prefix, torch.full((len(i),), D, dtype=torch.long)).numpy()
            per_seed.append(errors(out * (ss + 1e-8) + sm, true))
            rows.append(f"{D},{name},{len(i)},{per_seed[-1][0]:.3f},{per_seed[-1][1]:.4f}")
        p, r = np.mean(per_seed, axis=0)
        rows.append(f"{D},head_mean,{len(i)},{p:.3f},{r:.4f}")
    out = Path("results/S3/state_head_err.csv")
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
