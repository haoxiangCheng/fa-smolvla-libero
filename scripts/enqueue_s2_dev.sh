#!/usr/bin/env bash
# S2：Δ=0 门禁（30）+ dev 初态 30-49 的 Sync/NA/Skip(Δ=4) 落差测量（31-36，依赖门禁 PASS）。
cd "$(dirname "$0")/.."
G=results/S2/delta0_gate
cat > queue/pending/30_S2_delta0_gate.sh <<JOB
set -e
export HF_HUB_OFFLINE=1
python eval/test_async.py
C="--suite libero_spatial --task-ids 0 --seeds 1000 --init-start 30 --episodes-per-task 10 --video 0"
python eval/run_eval.py \$C --out $G/native
python eval/run_eval.py \$C --method na --delta 0 --out $G/na0
python eval/run_eval.py \$C --method skip --delta 0 --out $G/skip0
python eval/run_eval.py \$C --method na --delta 4 --out $G/na4
python eval/check_delta0.py $G
JOB
n=31
for s in libero_spatial libero_10; do
  for m in "sync 0" "na 4" "skip 4"; do
    set -- $m
    run=results/S2/dev_$1$2_$s
    cat > queue/pending/${n}_S2_dev_$1$2_$s.sh <<JOB
set -e
test -f $G/PASS
export HF_HUB_OFFLINE=1
python eval/run_eval.py --suite $s --method $1 --delta $2 --seeds 1000 --init-start 30 --episodes-per-task 20 --out $run
JOB
    n=$((n+1))
  done
done
ls queue/pending
