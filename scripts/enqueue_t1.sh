#!/usr/bin/env bash
# T1a（分辨率对等）与 T1b（改写拆解）入队。诊断（冻结后补充），不进入 v2 决策。plan_v2 §3。
# T1b identity 排最前：它应回到 E3/sync_id Spatial 附近，否则先停下排查管线（plan_v2 §5）。
cd "$(dirname "$0")/.."
G=results/S2/delta0_gate_v1/PASS
test -f $G || { echo "缺 $G"; exit 1; }
n=${START:-100}
job() {  # job <名称> <run_eval 参数...>
  local name=${n}_$1; shift
  cat > queue/pending/$name.sh <<JOB
set -e
test -f $G
export HF_HUB_OFFLINE=1
bash scripts/retry.sh python eval/run_eval.py --init-start 0 $*
JOB
  n=$((n+1))
}
S="--seeds 1000 2000 3000 --episodes-per-task 10"
job T1b_identity --suite libero_spatial --method sync --delta 0 $S --instruction para --split test --para-file configs/diag_para_identity.yaml --out results/T1/para_identity_libero_spatial
for s in libero_spatial libero_10; do
  job T1a_sync256_$s --suite $s --method sync --delta 0 --obs-size 256 $S --out results/T1/sync256_id_$s
  job T1a_skip256_$s --suite $s --method skip --delta 4 --obs-size 256 $S --out results/T1/skip256_id_$s
done
for v in tail mainclause neutral; do
  job T1b_$v --suite libero_spatial --method sync --delta 0 $S --instruction para --split test --para-file configs/diag_para_$v.yaml --out results/T1/para_${v}_libero_spatial
done
ls queue/pending
