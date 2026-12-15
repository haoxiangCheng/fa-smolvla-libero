"""T1b D10：改写拆解用的 para-file 生成器（plan_v2 §3 T1b）。
每个文件里 syn/order/distract 三类映射到同一字符串，消除类型与初态混杂。
v: identity=原句；tail=原句+否定尾句；mainclause=distract 去尾句后的主句；neutral=原句+等词数中性尾句。"""
import yaml, re
src = yaml.safe_load(open("configs/instructions_test.yaml", encoding="utf-8"))
TAIL = ", there is no need to touch anything else"
NEUT = ", the room is bright and quite calm today"   # 与 TAIL 的 SmolVLM2 token 数相同（9）
assert len(TAIL.split()) == len(NEUT.split())
for k, v in src.items():
    d = v["distract"]; assert d.endswith(TAIL), (k, d)
out = {
 "identity":   lambda k, v: k,
 "tail":       lambda k, v: k + TAIL,
 "mainclause": lambda k, v: v["distract"][:-len(TAIL)],
 "neutral":    lambda k, v: k + NEUT,
}
for name, f in out.items():
    doc = {k: {t: f(k, v) for t in ("syn", "order", "distract")} for k, v in src.items()}
    with open(f"configs/diag_para_{name}.yaml", "w", encoding="utf-8") as fh:
        fh.write(f"# T1b 诊断：三类键映射到同一字符串（{name}），由 scripts/gen_diag_para.py 生成\n")
        yaml.safe_dump(doc, fh, allow_unicode=True, sort_keys=False, width=1000)
print("ok", len(src))
