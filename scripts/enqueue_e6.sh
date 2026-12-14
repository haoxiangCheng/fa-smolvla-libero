#!/usr/bin/env bash
# E6 基线部分（93 起）：主底座去噪步数 {10,5,3} 与 ACT-L 的单环境延迟。Ours 待 2cpu 权重回传后补。
cd "$(dirname "$0")/.."
job() {  # job <序号_名称> <latency_bench 参数...>
  local name=$1; shift
  cat > queue/pending/$name.sh <<JOB
set -e
export HF_HUB_OFFLINE=1
python policy_server/latency_bench.py $*
JOB
}
job 93_E6_main_ns10 --out results/E6/main_ns10
job 94_E6_main_ns5 --num-steps 5 --out results/E6/main_ns5
job 95_E6_main_ns3 --num-steps 3 --out results/E6/main_ns3
job 96_E6_act_s1000 --policy act --ckpt checkpoints/act_lang_s1000/final.pt --out results/E6/act_s1000
