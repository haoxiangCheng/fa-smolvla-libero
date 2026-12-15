#!/usr/bin/env python
"""E7 素材：同任务/初态/种子的两方法关键帧对照图，与带指令、时间戳的演示视频。

用法（项目根）：python eval/make_media.py --root results/E3 --cond id --a na --b skip --cases spatial:0 spatial:4 long:1
失败案例单独出图：--a skip --b none --cases long:0 long:7
视频来自评测时保存的 videos/（每任务 init 0、首个种子一局），帧率 20 Hz = 控制频率，时间戳为仿真时间。
两臂在不同根目录：--root results/E3_2cpu --root-b results/CAL2cpu（--root 用于 a，--root-b 用于 b，缺省同 --root）。
"""
import argparse, csv, glob
from pathlib import Path

import yaml

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SUITES = {"spatial": "libero_spatial", "long": "libero_10"}
LABEL = {"sync": "Sync（无延迟）", "na": "NA（直接套用过期动作）", "skip": "Skip（跳过过期动作）", "ours": "Ours", "act": "ACT-L"}
COND = {"id": "训练分布内", "para": "指令改写", "pert": "场景扰动"}
FONT = Path.home() / ".cache/vla-hw3/NotoSansSC-Regular.ttf"  # 由 make_figures.py 生成
FPS = 20
PARA_YAML = Path(__file__).resolve().parents[1] / "configs/instructions_test.yaml"
_PARA = None


def show_instruction(raw, task, suite, tid):
    """para:<标签> 显示 instructions_test.yaml 的改写原文；查不到时报错退出。"""
    global _PARA
    raw = raw or task
    if not raw.startswith("para:"):
        return raw
    label = raw.split(":", 1)[1]
    if _PARA is None:
        _PARA = yaml.safe_load(PARA_YAML.read_text(encoding="utf-8"))
    if task not in _PARA or label not in _PARA[task]:
        raise SystemExit(f"指令原文查不到：{suite} T{tid} task={task!r} label={label!r}（{PARA_YAML}）")
    text = _PARA[task][label]
    print(f"[指令] {suite} T{tid} {raw} -> {text!r}（{PARA_YAML.name} 键 {task!r} 的 {label}）")
    return text


def font(size):
    return ImageFont.truetype(str(FONT), size)


def find(root, method, cond, suite, tid, seed):
    """返回 (帧列表, 是否成功, 实际指令)。"""
    run = f"{root}/{'ours_s' + str(seed) if method == 'ours' else method}_{cond}_{suite}"
    hits = glob.glob(f"{run}/videos/{suite}_t{tid}_i0_s{seed}_*.mp4")
    if len(hits) != 1:
        raise SystemExit(f"找不到唯一视频：{run} t{tid} -> {hits}")
    with open(f"{run}/episodes.csv", newline="") as f:
        row = next(r for r in csv.DictReader(f)
                   if (int(r["task_id"]), int(r["init_state"]), int(r["seed"])) == (tid, 0, seed))
    with av.open(hits[0]) as c:
        # 评测保存的 render() 画面左右镜像（牛奶盒文字反向），展示前翻正
        frames = [x.to_image().transpose(Image.FLIP_LEFT_RIGHT) for x in c.decode(video=0)]
    return frames, hits[0].endswith("_ok.mp4"), show_instruction(row.get("instruction"), row["task"], suite, tid)


def wrap(draw, text, f, width):
    lines, cur = [], ""
    for word in text.split(" "):
        nxt = f"{cur} {word}".strip()
        if draw.textlength(nxt, font=f) > width and cur:
            lines.append(cur)
            cur = word
        else:
            cur = nxt
    return lines + [cur]


def status(ok):
    return ("成功", "#008a17") if ok else ("失败", "#c62828")


def keyframes(runs, title, out, n=5, cell=368):
    pad, head, rowh = 12, 100, 44
    W = n * cell + (n + 1) * pad
    H = max(head + len(runs) * (cell + rowh + pad) + pad, 720)
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    d.text((pad, 10), title, font=font(34), fill="#111")
    d.text((pad, 58), "指令：" + runs[0][3], font=font(24), fill="#333")
    for r, (name, frames, ok, instr) in enumerate(runs):
        y = head + r * (cell + rowh + pad)
        word, color = status(ok)
        d.text((pad, y + 4), f"{LABEL[name]}：{word}，{len(frames) / FPS:.1f} s", font=font(26), fill=color)
        if instr != runs[0][3]:
            d.text((pad + 520, y + 6), "指令：" + instr, font=font(22), fill="#333")
        for i, k in enumerate(np.linspace(0, len(frames) - 1, n).round().astype(int)):
            x = pad + i * (cell + pad)
            im.paste(frames[k].resize((cell, cell), Image.LANCZOS), (x, y + rowh))
            tag = f"t = {k / FPS:.1f} s"
            d.rectangle((x, y + rowh, x + d.textlength(tag, font=font(22)) + 14, y + rowh + 32), fill="black")
            d.text((x + 7, y + rowh), tag, font=font(22), fill="white")
    im.save(out)
    print(out)


def video(name, frames, ok, instr, cond, out, size=736):
    f, small = font(24), font(20)
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    lines = wrap(probe, instr, f, size - 24)
    bar = 44 + 32 * len(lines)
    bar += bar % 2
    word, color = status(ok)
    with av.open(str(out), "w") as c:
        s = c.add_stream("libx264", rate=FPS)
        s.width, s.height, s.pix_fmt = size, size + bar, "yuv420p"
        s.options = {"crf": "20"}
        total = len(frames) + FPS  # 结尾停 1 s 显示结果
        for k in range(total):
            im = Image.new("RGB", (size, size + bar), "black")
            im.paste(frames[min(k, len(frames) - 1)].resize((size, size), Image.LANCZOS), (0, bar))
            d = ImageDraw.Draw(im)
            d.text((12, 6), f"{LABEL[name]} | {COND[cond]}", font=small, fill="#ccc")
            d.text((size - 130, 6), f"t = {min(k, len(frames) - 1) / FPS:5.1f} s", font=small, fill="white")
            for i, line in enumerate(lines):
                d.text((12, 36 + 32 * i), line, font=f, fill="white")
            if k >= len(frames) - 1:
                d.rectangle((12, bar + 12, 108, bar + 56), fill=color)
                d.text((34, bar + 17), word, font=f, fill="white")
            for p in s.encode(av.VideoFrame.from_image(im)):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    secs = total / FPS
    assert secs <= 30, f"{out} 超过 30 s：{secs}"
    print(out, f"{secs:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/E3")
    ap.add_argument("--cond", default="id", choices=list(COND))
    ap.add_argument("--a", default="na", help="对照方法")
    ap.add_argument("--b", default="skip", help="改进方法；none 表示只出 a（失败案例）")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--root-b", default=None, help="b 方法的单独结果根目录，缺省与 --root 相同")
    ap.add_argument("--cases", nargs="+", required=True, help="套件:任务号，如 spatial:0")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--out", default="results/figures")
    a = ap.parse_args()
    out = Path(a.out)
    vids = out.parent / "videos"
    out.mkdir(parents=True, exist_ok=True)
    vids.mkdir(parents=True, exist_ok=True)
    for case in a.cases:
        short, tid = case.split(":")
        methods = [a.a] + ([] if a.b == "none" else [a.b])
        run_roots = {a.a: a.root, a.b: a.root_b or a.root}
        runs = [(m, *find(run_roots[m], m, a.cond, SUITES[short], int(tid), a.seed)) for m in methods]
        stem = f"{a.cond}_{short}_task{tid}_{'_vs_'.join(methods)}"
        title = f"{SUITES[short]} T{tid} | {COND[a.cond]} | init 0，种子 {a.seed}，Δ=4"
        keyframes(runs, title, out / f"keyframes_{stem}.png")
        if not a.no_video:
            for name, frames, ok, instr in runs:
                video(name, frames, ok, instr, a.cond,
                      vids / f"{a.cond}_{short}_task{tid}_{name}_{'ok' if ok else 'fail'}.mp4")


if __name__ == "__main__":
    main()
