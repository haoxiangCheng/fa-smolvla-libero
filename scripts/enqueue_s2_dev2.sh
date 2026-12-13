#!/usr/bin/env bash
# S2 dev 评测第二批（43 起）：A2、PARA/PERT 校准、ACT-L 三种子。dev 初态 30-49，每任务 20 局。
cd "$(dirname "$0")/.."
job() {  # job <序号_名称> <前置文件> <run_eval 参数...>
  local name=$1 need=$2; shift 2
  cat > queue/pending/$name.sh <<JOB
set -e
test -f $need
export HF_HUB_OFFLINE=1
bash scripts/retry.sh python eval/run_eval.py --init-start 30 --episodes-per-task 20 $*
JOB
}
n=43
G=results/S2/delta0_gate/PASS
for c in "skip4ex:--method skip --delta 4 --extrap" "na4ex:--method na --delta 4 --extrap" \
         "para_skip4:--method skip --delta 4 --instruction para --split dev" \
         "pert_skip4:--method skip --delta 4 --perturb --split dev"; do
  for s in libero_spatial libero_10; do
    tag=${c%%:*}
    job ${n}_S2_dev_${tag}_$s $G --suite $s --seeds 1000 ${c#*:} --out results/S2/dev_${tag}_$s
    n=$((n+1))
  done
done
for seed in 1000 2000 3000; do
  ck=checkpoints/act_lang_s$seed/final.pt
  for s in libero_spatial libero_10; do
    job ${n}_E1_dev_act_s${seed}_$s $ck --suite $s --policy act --ckpt $ck --obs-size 256 --method skip --delta 4 --seeds $seed --out results/E1/dev_act_s${seed}_skip4_$s
    n=$((n+1))
  done
done
ls queue/pending
