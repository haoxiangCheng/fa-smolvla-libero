#!/usr/bin/env bash
# bash scripts/pack.sh [学号] [姓名]
# PACK_ROOT 指定输出目录，SKIP_WEIGHTS=1 跳过权重，WITH_ACTIONS=0 跳过轨迹。
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-}
if [ -z "$PY" ]; then if [ -x .env/bin/python ]; then PY=.env/bin/python; else PY=python3; fi; fi
ID=${1:-}; NAME=${2:-}
SHA=$(git rev-parse --short HEAD)
PKG=${ID:+$ID-}${NAME:+$NAME-}赛道A
[ -n "$ID" ] || PKG=vla-hw3-$SHA-赛道A
ROOT=${PACK_ROOT:-_pack}
OUT=$ROOT/$PKG
WEIGHTS=(checkpoints/act_lang_s1000/final.pt checkpoints/act_lang_s2000/final.pt checkpoints/act_lang_s3000/final.pt
         checkpoints/fa_L2_s1000/final.pt checkpoints/fa_L2_s2000/final.pt checkpoints/fa_L2_s3000/final.pt)
# supp_stats.py 读到的 run（ID/PARA/PERT + 延迟扫描 D0/D2/D8 + 归因阶梯 L0/L1/A2）；图 3 由上面 9 份日志复现
NEED_NPZ=(CAL2cpu/sync_id CAL2cpu/na_id CAL2cpu/skip_id
          E3_2cpu/ours_s*_id E3_2cpu/sync_para E3_2cpu/na_para E3_2cpu/skip_para E3_2cpu/ours_s*_para
          E3_2cpu/sync_pert E3_2cpu/na_pert E3_2cpu/skip_pert E3_2cpu/ours_s*_pert
          E4/skip_d0 E4/skip_d2 E4/skip_d8 E4/ours_s*_d0 E4/ours_s*_d2 E4/ours_s*_d8
          E5/l0_s*_skip4 E5/l1_s*_skip4 E5/a2_skip4)

rm -rf "$OUT" "$ROOT/$PKG.zip"
mkdir -p "$OUT/code" "$OUT/weights"

echo "== 代码快照（git archive HEAD=$SHA）=="
git archive --format=tar HEAD | tar -xf - -C "$OUT/code"
echo "== 逐局记录（排除 videos/ 与 actions/，这两类单独处理）=="
tar -czf - --exclude=videos --exclude=actions results configs/kin_gain.yaml | tar -xzf - -C "$OUT/code"

echo "== 9 份 FA 训练日志（图 3 训练曲线）=="
shopt -s nullglob
n=0
for f in checkpoints/fa_L?_s*/train_log.csv; do
  d=$(dirname "$f"); mkdir -p "$OUT/code/$d"; cp "$f" "$OUT/code/$d/"
  n=$((n + 1))
done
echo "  写入 $n 份（期望 9）"; [ "$n" = 9 ] || echo "  WARN 实际 $n 份，先 ls checkpoints/fa_L*_s*/train_log.csv 核对" >&2

if [ "${WITH_ACTIONS:-1}" = 1 ]; then
  echo "== 必要 npz（supp_stats.py 复算表 6a）=="
  files=0
  for pat in "${NEED_NPZ[@]}"; do
    hit=0
    for d in results/$pat"_libero_"*; do   # 实际目录名带 _libero_<suite> 后缀（supp_stats.py 同口径）
      [ -d "$d/actions" ] || continue
      mkdir -p "$OUT/code/$d/actions"
      cp "$d"/actions/*.npz "$OUT/code/$d/actions/"
      files=$((files + $(ls "$d"/actions/*.npz | wc -l))); hit=1
    done
    [ "$hit" = 1 ] || echo "  WARN 缺 results/$pat/actions（该 run 未跑或已清理）" >&2
  done
  echo "  actions/*.npz $files 个，$(du -sh "$OUT/code/results" | cut -f1)"
else
  echo "== 跳过 actions/*.npz（WITH_ACTIONS=0）：表 6a 需由远端原始 npz 复算 =="
fi

if [ "${SKIP_WEIGHTS:-0}" != 1 ]; then
  echo "== 权重（weights/<run>.pt）=="
  for w in "${WEIGHTS[@]}"; do
    run=$(basename "$(dirname "$w")")
    if [ -f "$w" ]; then cp "$w" "$OUT/weights/$run.pt"; echo "  $run.pt"
    else echo "  WARN 缺 $w" >&2; fi
  done
else
  echo "== SKIP_WEIGHTS=1：不含权重 =="
fi

echo "== zip =="
"$PY" - "$PKG" "$ROOT" <<'PY'
import os, sys, zipfile
pkg, root = sys.argv[1], sys.argv[2]
src = os.path.join(root, pkg)
dst = os.path.join(root, pkg + ".zip")
n = 0
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for r, _, fs in os.walk(src):
        for f in fs:
            p = os.path.join(r, f)
            z.write(p, os.path.relpath(p, root))
            n += 1
print(f"{dst}  {os.path.getsize(dst) / 1e6:.0f} MB  {n} files")
PY
echo "== 分量 =="
du -sh "$OUT/code" "$OUT/weights" 2>/dev/null || true
echo "PACK_DONE $ROOT/$PKG.zip（报告/图/视频由本地 最终提交/pack.sh 合入）"
