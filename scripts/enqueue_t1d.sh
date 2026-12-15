#!/usr/bin/env bash
# T1d（I4）独占计时：入队时须为队列最后（序号 109x），运行时 lab-wsl 上无其他 GPU 任务。
# 轮换 种子 {1000,2000} × 初态 {0,1}；冷启动（前 20 次请求）与稳态分开；按回合自助区间。
cd "$(dirname "$0")/.."
R="--seeds 1000 2000 --inits 0 1 --cold-n 20"
job() { local name=$1; shift; printf "set -e\nexport HF_HUB_OFFLINE=1\n%s\n" "$*" > queue/pending/$name.sh; }
job 109_T1d_lat_main_ns10 python policy_server/latency_bench.py $R --out results/T1/lat_main_ns10
for n in 10 5 3; do
  job 109_T1d_lat_ours_ns$n python policy_server/latency_bench.py --policy fa --ckpt checkpoints/fa_L2_s1000/final.pt --num-steps $n $R --out results/T1/lat_ours_ns$n
done
