#!/usr/bin/env bash
# T2 Stage C dev 闭环：L1 / L2a / L2h（A2 配方，种子 1000）× 两套件，Δ4，dev 初态 30-49，种子 1000，2cpu 同机。
# 对照臂复用 results/T2/B_base_skip_*（同机同初态）。
cd "$(dirname "$0")/.."
n=300
for s in libero_spatial libero_10; do
  for a in L1 L2a L2h; do
    cat > queue/pending/${n}_T2C_${a}_$s.sh <<JOB
set -e
export HF_HUB_OFFLINE=1
bash scripts/retry.sh python eval/run_eval.py --init-start 30 --episodes-per-task 20 --seeds 1000 --method skip --delta 4 --suite $s --policy fa --ckpt checkpoints/T2/C_$a/final.pt --out results/T2/C_${a}_skip_$s
JOB
    n=$((n+1))
  done
done
ls queue/pending
