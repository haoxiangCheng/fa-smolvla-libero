"""把 lerobot/libero 的 Spatial+Long 帧一次性解码成 JPEG 缓存（训练时免 av1 随机解码）。纯 CPU。
输出 data/act_cache/：frames.bin（按 帧×相机 顺序拼接的 JPEG q95）、offsets.npy、state.npy、action.npy、
task.npy、episode.npy、meta.yaml（任务文本与套件）。用法：python train/prep_act_data.py
"""
import glob, os
from multiprocessing import Pool
from pathlib import Path
import av, cv2, numpy as np, pandas as pd, yaml

CAMS = ["observation.images.image", "observation.images.image2"]
OUT = Path("data/act_cache")


def decode_file(job):
    """解码一个视频文件，返回 {(全局帧号, 相机号): jpeg}。帧号由时间戳换算，逐段核对帧数。"""
    path, cam, fps, segs = job   # segs: [(起始时间戳, 长度, 缓存内起始行)]
    cv2.setNumThreads(0)
    want = {}
    for t0, n, row in segs:
        f0 = int(round(t0 * fps))
        for i in range(n):
            want[f0 + i] = row + i
    out = {}
    with av.open(path) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        for fr in c.decode(s):
            idx = int(round(fr.time * fps))
            if idx in want:
                bgr = fr.to_ndarray(format="bgr24")
                out[(want[idx], cam)] = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
    assert len(out) == len(want), f"{path}: 解出 {len(out)} 帧，应为 {len(want)}"
    return out


DATA_REV = os.environ.get("LIBERO_DATA_REV", "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4")  # 本作业所用 lerobot/libero 版本


def dataset_root():
    """按固定 revision 找 lerobot/libero 快照：先 LeRobot 自己的缓存（HF_LEROBOT_HOME/hub，默认 HF_HOME/lerobot/hub），
    再 huggingface_hub 缓存（HF_HUB_CACHE，默认 HF_HOME/hub；scripts/setup_env.sh 下载到这里）。"""
    hf_home = Path(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")))
    cands = [Path(os.environ["HF_LEROBOT_HOME"]) / "hub" if os.environ.get("HF_LEROBOT_HOME") else hf_home / "lerobot" / "hub",
             Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))]
    for c in cands:
        p = c / "datasets--lerobot--libero" / "snapshots" / DATA_REV
        if (p / "meta" / "tasks.parquet").exists():
            return p
    raise SystemExit(f"找不到 lerobot/libero@{DATA_REV[:8]} 快照（已查 {[str(c) for c in cands]}）；先运行 scripts/setup_env.sh")


def main():
    S = dataset_root()
    print("数据快照:", S)
    tasks = pd.read_parquet(S / "meta/tasks.parquet")
    text = {int(v): k for k, v in tasks.task_index.items()}
    from libero.libero import benchmark
    B = benchmark.get_benchmark_dict()
    suite_of = {}
    for suite in ("libero_spatial", "libero_10"):
        for i in range(10):
            lang = B[suite]().get_task(i).language
            (ti,) = [k for k, v in text.items() if v == lang]
            suite_of[ti] = suite
    d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(S / "data/*/*.parquet")))], ignore_index=True)
    d = d[d.task_index.isin(suite_of)].sort_values("index").reset_index(drop=True)
    eps = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(S / "meta/episodes/*/*.parquet")))])
    eps = eps[eps.episode_index.isin(d.episode_index.unique())].sort_values("episode_index")
    row0 = d.reset_index(drop=True).assign(row=np.arange(len(d))).groupby("episode_index").row.first()
    fps = 10.0
    jobs = []
    for cam, key in enumerate(CAMS):
        p = f"videos/{key}/"
        for (ci, fi), g in eps.groupby([p + "chunk_index", p + "file_index"]):
            segs = [(float(r[p + "from_timestamp"]), int(r["length"]), int(row0[r["episode_index"]]))
                    for _, r in g.iterrows()]
            jobs.append((str(S / f"{p}chunk-{int(ci):03d}/file-{int(fi):03d}.mp4"), cam, fps, segs))
    OUT.mkdir(parents=True, exist_ok=True)
    N = len(d)
    blobs = {}
    with Pool(8) as pool:
        for k, out in enumerate(pool.imap_unordered(decode_file, jobs)):
            blobs.update(out)
            print(f"{k + 1}/{len(jobs)} frames={len(blobs)}", flush=True)
    offsets = np.zeros(N * 2 + 1, np.int64)
    with open(OUT / "frames.bin", "wb") as f:
        for i in range(N):
            for cam in range(2):
                b = blobs.pop((i, cam))
                f.write(b)
                offsets[i * 2 + cam + 1] = offsets[i * 2 + cam] + len(b)
    np.save(OUT / "offsets.npy", offsets)
    np.save(OUT / "state.npy", np.stack(d["observation.state"].to_numpy()).astype(np.float32))
    np.save(OUT / "action.npy", np.stack(d["action"].to_numpy()).astype(np.float32))
    np.save(OUT / "task.npy", d.task_index.to_numpy().astype(np.int64))
    np.save(OUT / "episode.npy", d.episode_index.to_numpy().astype(np.int64))
    (OUT / "meta.yaml").write_text(yaml.safe_dump({"tasks": {k: [suite_of[k], text[k]] for k in sorted(suite_of)},
                                                   "frames": N, "snapshot": S.name}, allow_unicode=True))
    print("done", N, offsets[-1] / 2**30, "GiB")


if __name__ == "__main__":
    main()
