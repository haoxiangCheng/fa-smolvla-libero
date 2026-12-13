#!/usr/bin/env bash
# S1 吞吐/显存实测：bash scripts/bench.sh
cd "$(dirname "$0")/.."; source scripts/env.sh; export HF_HUB_OFFLINE=1
mkdir -p results/S1; echo "suite,n_envs,ep,wall_s,env_wall_s,sum_sr,peak_gpu_mib,mean_gpu_util,peak_ram_gib,batch_steps" > results/S1/bench.csv
for cfg in "libero_spatial 5" "libero_spatial 10" "libero_spatial 20" "libero_10 10" "libero_10 20"; do
  set -- $cfg; out=results/S1/bench_$1_$2; rm -rf $out
  ( while true; do echo "$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | head -1), $(free -m | awk '/Mem:/{print $3}')"; sleep 2; done ) > results/S1/smi.txt & mon=$!
  t0=$(date +%s)
  timeout 1800 python eval/run_eval.py --suite $1 --task-ids 0 --seeds 1000 --episodes-per-task $2 --n-envs $2 --video 0 --out $out 2>logs/bench_$1_$2.err > logs/bench_$1_$2.out; rc=$?
  t1=$(date +%s); kill $mon
  python - "$1" "$2" "$out" "$((t1-t0))" $rc >> results/S1/bench.csv <<'PY'
import sys, csv
s, n, out, tw, rc = sys.argv[1:]
m = [list(map(float, l.split(","))) for l in open("results/S1/smi.txt") if l.strip()]
try: rows = list(csv.DictReader(open(out + "/episodes.csv")))
except FileNotFoundError: rows = []
wall = rows[0]["wall_s"] if rows else f"FAIL rc={rc}"
print(",".join(map(str, [s, n, len(rows), wall, tw, sum(int(r["success"]) for r in rows), max(x[0] for x in m),
      round(sum(x[1] for x in m) / len(m)), round(max(x[2] for x in m) / 1024, 1), max((int(r["steps"]) for r in rows), default=0)])))
PY
done
cat results/S1/bench.csv
