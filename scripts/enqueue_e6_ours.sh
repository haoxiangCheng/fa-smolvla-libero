#!/usr/bin/env bash
# E6 Ours 部分：单环境延迟（fa_L2_s1000，含一次底座 10 步同批对照）与去噪步数 {10,5,3} 回测（test 初态 0-9，Δ=4 Skip 时序）。
cd "$(dirname "$0")/.."
job() {  # job <序号_名称> <命令...>
  local name=$1; shift
  printf 'set -e\nexport HF_HUB_OFFLINE=1\n%s\n' "$*" > queue/pending/$name.sh
}
job 99_E6st0_lat_main_ns10 python policy_server/latency_bench.py --out results/E6/main_ns10_r2
for n in 10 5 3; do
  job 99_E6st0_lat_ours_ns$n python policy_server/latency_bench.py --policy fa --ckpt checkpoints/fa_L2_s1000/final.pt --num-steps $n --out results/E6/ours_ns$n
done
for s in 1000 2000 3000; do
  for suite in libero_spatial libero_10; do
    for n in 10 5 3; do
      job 99_E6st1_s${s}_${suite}_ns$n bash scripts/retry.sh python eval/run_eval.py --policy fa --ckpt checkpoints/fa_L2_s$s/final.pt \
        --seeds $s --suite $suite --method skip --delta 4 --num-steps $n --video 0 --out results/E6_steps/ours_s${s}_ns${n}_$suite
    done
  done
done
