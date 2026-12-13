"""S1 必查：相机内容/方向、状态一致性、夹爪方向、控制频率。输出 results/S1/{checks.json,camera_compare.png}。"""
import json, os
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.sim.integrations.libero import LiberoEnv, _get_suite
from lerobot.processor.env_processor import LiberoProcessorStep

out = Path("results/S1"); out.mkdir(parents=True, exist_ok=True)
suite = _get_suite("libero_spatial")
lang = suite.get_task(0).language
meta_ds = LeRobotDataset("lerobot/libero")
hf = meta_ds.hf_dataset.with_format("numpy")
tasks = meta_ds.meta.tasks  # DataFrame: index=任务文本, task_index
tidx = int(tasks.loc[lang, "task_index"])
ti = np.asarray(hf["task_index"]); ep = np.asarray(hf["episode_index"])
eps = sorted(set(ep[ti == tidx].tolist()))
S = np.stack(hf["observation.state"]); A = np.stack(hf["action"])
res = {"task": lang, "ds_task_index": tidx, "ds_episodes": len(eps), "ds_fps": meta_ds.fps}

# 夹爪方向：action[6] 与之后 3 帧夹爪开口(qpos0-qpos1)变化的关系
same = ep[3:] == ep[:-3]
w = S[:, 6] - S[:, 7]; dw = (w[3:] - w[:-3])[same]; g = A[:-3, 6][same]
res["gripper"] = {f"action={v:+d}": float(dw[g == v].mean()) for v in (-1, 1)}

# 位移/动作斜率（全数据集）
def slope(s, a, m):
    d = s[1:, :3] - s[:-1, :3]; a = a[:-1, :3]
    return [float((d[m, k] * a[m, k]).sum() / (a[m, k] ** 2).sum()) for k in range(3)]
res["slope_dataset"] = slope(S, A, ep[1:] == ep[:-1])

step = LiberoProcessorStep()
def proc(o):
    rs = o["robot_state"]
    t = lambda x: torch.from_numpy(np.asarray(x).copy())[None]
    od = {"observation.robot_state": {"eef": {"pos": t(rs["eef"]["pos"]), "quat": t(rs["eef"]["quat"])},
                                      "gripper": {"qpos": t(rs["gripper"]["qpos"])}},
          "observation.images.image": t(o["pixels"]["image"]).permute(0, 3, 1, 2),
          "observation.images.image2": t(o["pixels"]["image2"]).permute(0, 3, 1, 2)}
    od = step.observation(od)
    img = lambda k: od[k][0].permute(1, 2, 0).numpy()
    return od["observation.state"][0].numpy(), img("observation.images.image"), img("observation.images.image2")

i0 = int(np.nonzero(ep == eps[0])[0][0])
item = meta_ds[i0]
ds_imgs = [(item[k].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
           for k in ("observation.images.image", "observation.images.image2")]
for freq in (20, 10):
    env = LiberoEnv(suite, 0, "libero_spatial", obs_type="pixels_agent_pos",
                    observation_height=256, observation_width=256, control_freq=freq)
    o, _ = env.reset(seed=0)
    s0, im1, im2 = proc(o)
    if freq == 20:
        res["state_env_init"] = s0.round(4).tolist()
        res["state_ds_first"] = S[i0].round(4).tolist()
        tiles = ds_imgs + [im1.astype(np.uint8), im2.astype(np.uint8)]
        canvas = Image.new("RGB", (512, 512))
        for j, (t, name) in enumerate(zip(tiles, ["ds image", "ds image2", "env image", "env image2"])):
            c = Image.fromarray(t); ImageDraw.Draw(c).text((5, 5), name, fill=(255, 0, 0))
            canvas.paste(c, (256 * (j % 2), 256 * (j // 2)))
        canvas.save(out / "camera_compare.png")
    # 回放若干示范动作，比较同一斜率
    Ss, Aa, mm = [], [], []
    for e in eps[:5]:
        o, _ = env.reset(seed=0); traj = [proc(o)[0]]; acts = A[ep == e]
        for a in acts:
            o, *_ = env.step(a.astype(np.float32)); traj.append(proc(o)[0])
        traj = np.stack(traj[:-1])
        Ss.append(traj); Aa.append(acts); mm.append(np.r_[np.ones(len(acts) - 1, bool), False])
    Ss, Aa, mm = np.concatenate(Ss), np.concatenate(Aa), np.concatenate(mm)
    res[f"slope_env_{freq}hz"] = slope(Ss, Aa, mm[:-1])
    env.close()
(out / "checks.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps(res, ensure_ascii=False))
