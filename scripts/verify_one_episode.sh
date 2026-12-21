#!/usr/bin/env bash
# bash scripts/verify_one_episode.sh [suite] [task_id] [seed]
# 比较 native、sync (Δ=0) 和 FA-L2 (Δ=4)。OUT 指定结果目录，FA_CKPT 指定权重。
set -euo pipefail
cd "$(dirname "$0")/.."; source scripts/env.sh; export HF_HUB_OFFLINE=1
suite=${1:-libero_spatial}; tid=${2:-0}; seed=${3:-1000}
OUT=${OUT:-results/verify}
if [ -z "${FA_CKPT:-}" ]; then
  FA_CKPT=checkpoints/fa_L2_s1000/final.pt
  [ -f "$FA_CKPT" ] || FA_CKPT=../weights/fa_L2_s1000.pt
fi
[ -f "$FA_CKPT" ] || { echo "缺 Ours 权重 $FA_CKPT（可用 FA_CKPT= 指定）" >&2; exit 1; }

one() {  # 名字 + run_eval 参数
  local name=$1; shift
  local out=$OUT/${suite}_t${tid}_s${seed}_$name
  rm -rf "$out"
  echo "== $name: $* =="
  python eval/run_eval.py --suite "$suite" --task-ids "$tid" --seeds "$seed" \
    --episodes-per-task 1 --n-envs 1 --video 1 --out "$out" "$@"
  tail -n 1 "$out/episodes.csv"; ls "$out/videos"
}

one native --method native
one sync   --method sync --delta 0
# S3 学习型方法按 Skip 时序部署（Δ=0 即同步），init 从 0 起，与协议初态划分一致
one fa --policy fa --ckpt "$FA_CKPT" --method skip --delta 4 --init-start 0
echo VERIFY_DONE
