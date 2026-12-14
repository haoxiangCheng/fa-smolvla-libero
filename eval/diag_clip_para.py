"""诊断：ACT-L 用的 CLIP 句向量下，PARA 改写指令的最近邻是否仍是原任务指令（20 个任务闭集）。"""
import sys, yaml, torch
sys.path.insert(0, "train")
from act_lang import encode_text
para = yaml.safe_load(open("configs/instructions_test.yaml", encoding="utf-8"))
tasks = list(para)
n = lambda e: torch.nn.functional.normalize(e.float(), dim=-1)
E = n(encode_text(tasks, "cpu"))
off = (E @ E.T).fill_diagonal_(-1)
print(f"任务数 {len(tasks)}；原指令两两余弦 max {off.max():.3f} mean {(E@E.T)[~torch.eye(len(tasks),dtype=bool)].mean():.3f}")
for k in ("syn", "order", "distract"):
    P = n(encode_text([para[t][k] for t in tasks], "cpu"))
    S = P @ E.T
    hit = (S.argmax(1) == torch.arange(len(tasks))).sum().item()
    print(f"{k}: 最近邻=原任务 {hit}/{len(tasks)}；与原指令余弦均值 {S.diag().mean():.3f}")
