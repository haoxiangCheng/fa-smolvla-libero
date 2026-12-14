#!/usr/bin/env bash
# S2 E3 非学习行（57 起）：{Sync,NA,Skip,ACT-L} × 2 套件 × {ID,PARA,PERT}，Δ=4，test 划分。
# 每格 init 0-9 × 3 种子；主比较 Skip×ID 用 init 0-19。须在 tag protocol-v1 之后运行。
cd "$(dirname "$0")/.."
G=results/S2/delta0_gate_v1/PASS
test "$(git describe --tags --exact-match HEAD)" = protocol-v1 || { echo "HEAD 不是 protocol-v1"; exit 1; }
n=57
job() {  # job <名称> <前置文件> <run_eval 参数...>
  local name=${n}_$1 need=$2; shift 2
  cat > queue/pending/$name.sh <<JOB
set -e
test -f $need
export HF_HUB_OFFLINE=1
bash scripts/retry.sh python eval/run_eval.py --init-start 0 $*
JOB
  n=$((n+1))
}
for c in "id:" "para:--instruction para --split test" "pert:--perturb --split test"; do
  cond=${c%%:*}; flags=${c#*:}
  for s in libero_spatial libero_10; do
    for m in "sync 0" "na 4" "skip 4"; do
      set -- $m
      ep=10; [ $1 = skip ] && [ $cond = id ] && ep=20
      job E3_$1_${cond}_$s $G --suite $s --method $1 --delta $2 --seeds 1000 2000 3000 \
        --episodes-per-task $ep $flags --out results/E3/$1_${cond}_$s
    done
    for seed in 1000 2000 3000; do
      ck=checkpoints/act_lang_s$seed/final.pt
      job E3_act_s${seed}_${cond}_$s $ck --suite $s --policy act --ckpt $ck --obs-size 256 --method skip --delta 4 \
        --seeds $seed --episodes-per-task 10 $flags --out results/E3/act_s${seed}_${cond}_$s
    done
  done
done
ls queue/pending
