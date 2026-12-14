#!/usr/bin/env bash
# 一键复现入口（草案：学习型 L0/L1/L2 待 s3-2cpu 分支并入后补 s3 阶段）。
# 用法（项目根）：bash scripts/reproduce.sh <verify|e0|act|e3|e4|e5|e6|stats|figures> ...
#   DRY=1 只打印命令不执行。评测可断点续跑（按 episodes.csv 跳过已完成的局）。
#   结果默认写到 results_repro/，不覆盖随包提交的 results/；设 OUT=results 可改。
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
OUT=${OUT:-results_repro}
SEEDS="1000 2000 3000"
SUITES="libero_spatial libero_10"

run() { echo "+ $*"; [ "${DRY:-0}" = 1 ] || "$@"; }
ev() { run bash scripts/retry.sh python eval/run_eval.py "$@"; }

verify() { run bash scripts/verify_one_episode.sh; }

e0() {
  for s in libero_spatial libero_10 libero_object libero_goal; do ev --suite $s --out $OUT/E0/main_$s; done
  ev --policy reference --suite libero_spatial --out $OUT/E0/reference_libero_spatial
}

act() {   # ACT-L：数据缓存 → 3 个训练种子
  run python train/prep_act_data.py
  for seed in $SEEDS; do run python train/train_act_lang.py --seed $seed; done
}

e3() {    # {Sync,NA,Skip,ACT-L} × 2 套件 × {ID,PARA,PERT}，Δ=4
  for cond in id para pert; do
    case $cond in id) f="";; para) f="--instruction para --split test";; pert) f="--perturb --split test";; esac
    for s in $SUITES; do
      for m in "sync 0" "na 4" "skip 4"; do
        set -- $m
        ep=10; if [ $1 = skip ] && [ $cond = id ]; then ep=20; fi
        ev --suite $s --method $1 --delta $2 --seeds $SEEDS --episodes-per-task $ep $f --out $OUT/E3/$1_${cond}_$s
      done
      for seed in $SEEDS; do
        ev --suite $s --policy act --ckpt checkpoints/act_lang_s$seed/final.pt --obs-size 256 --method skip --delta 4 \
          --seeds $seed --episodes-per-task 10 $f --out $OUT/E3/act_s${seed}_${cond}_$s
      done
    done
  done
}

e4() {    # 延迟扫描；Δ=4 的行在 e3
  for s in $SUITES; do
    for m in "skip 0" "skip 2" "skip 8" "na 2" "na 8"; do
      set -- $m
      ev --suite $s --method $1 --delta $2 --out $OUT/E4/$1_d$2_$s
    done
  done
}

e5() {    # 免训练运动学外推（增益 configs/kin_gain.yaml，重标定：python eval/kin_extrap.py fit）
  for s in $SUITES; do
    for m in skip na; do ev --suite $s --method $m --delta 4 --extrap --out $OUT/E5/a2_${m}4_$s; done
  done
}

e6() {    # 单环境延迟；运行时 GPU 上不要有其他进程
  for n in 10 5 3; do run python policy_server/latency_bench.py --num-steps $n --out $OUT/E6/main_ns$n; done
  run python policy_server/latency_bench.py --policy act --ckpt checkpoints/act_lang_s1000/final.pt --out $OUT/E6/act_s1000
}

stats() { # E3 ID 配对统计（两套件目录合并；act 三个种子合并）。主比较只取 Skip 的 init<10 时见报告说明
  local d=$OUT/E3
  run python eval/aggregate.py \
    --run sync=$d/sync_id_libero_spatial $d/sync_id_libero_10 \
    --run na=$d/na_id_libero_spatial $d/na_id_libero_10 \
    --run skip=$d/skip_id_libero_spatial $d/skip_id_libero_10
}

figures() { run python eval/make_figures.py; run python eval/make_media.py; run python eval/make_checklist.py; }  # 读 results/

[ $# -gt 0 ] || { sed -n 2,6p "$0"; exit 2; }
for stage in "$@"; do
  case $stage in verify|e0|act|e3|e4|e5|e6|stats|figures) $stage;; *) echo "未知阶段: $stage"; exit 2;; esac
done
