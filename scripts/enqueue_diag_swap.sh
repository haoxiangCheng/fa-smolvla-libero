#!/usr/bin/env bash
# 诊断（非正式结果）：ACT-L s1000 换成同套件另一任务的指令，检查它是否读指令。Skip Δ4，init 0-9，种子 1000。
cd "$(dirname "$0")/.."
for su in libero_spatial libero_10; do
  cat > queue/pending/98_diag_act_swap_$su.sh <<JOB
set -e
export HF_HUB_OFFLINE=1
python eval/run_eval.py --policy act --ckpt checkpoints/act_lang_s1000/final.pt --init-start 0 --method skip --delta 4 --obs-size 256 --episodes-per-task 10 --video 0 --suite $su --seeds 1000 --instruction para --split test --para-file configs/diag_instructions_swap.yaml --out results/S3/diag_act_swap_$su
JOB
done
