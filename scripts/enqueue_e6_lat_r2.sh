#!/usr/bin/env bash
# E6 延迟重测 r2：E6st0 期间 ours_ns3 replay 受 GPU 争用（e2e p50 75 < replay p50 160），队列空闲时同批重测 4 项。
cd "$(dirname "$0")/.."
job() { local n=$1; shift; printf "set -e\nexport HF_HUB_OFFLINE=1\n%s\n" "$*" > queue/pending/$n.sh; }
job 99_E6st2_lat_main_ns10 python policy_server/latency_bench.py --out results/E6/main_ns10_r3
for n in 10 5 3; do
  job 99_E6st2_lat_ours_ns$n python policy_server/latency_bench.py --policy fa --ckpt checkpoints/fa_L2_s1000/final.pt --num-steps $n --out results/E6/ours_ns${n}_r2
done
