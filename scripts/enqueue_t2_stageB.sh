#!/usr/bin/env bash
# T2 Stage B：闸门 A 选出 A4、A2（按终点 flow7 排序：0.058917 / 0.05898；A1 0.05906；A3 补零维漂移被淘汰）。
# 臂：底座 Skip、L0(A4)、L0(A2)；Δ4，两套件，dev 初态 30-49，种子 1000，全部 2cpu 同机。
cd "$(dirname "$0")/.."
job() { local name=$1; shift
  cat > queue/pending/$name.sh <<JOB
set -e
export HF_HUB_OFFLINE=1
bash scripts/retry.sh python eval/run_eval.py --init-start 30 --episodes-per-task 20 --seeds 1000 --method skip --delta 4 $*
JOB
}
n=200
for s in libero_spatial libero_10; do
  job ${n}_T2B_base_skip_$s --suite $s --out results/T2/B_base_skip_$s; n=$((n+1))
  for a in A4 A2; do
    job ${n}_T2B_L0${a}_skip_$s --suite $s --policy fa --ckpt checkpoints/T2/$a/final.pt --out results/T2/B_L0${a}_skip_$s; n=$((n+1))
  done
done
ls queue/pending
