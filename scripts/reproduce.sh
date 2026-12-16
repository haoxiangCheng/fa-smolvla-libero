#!/usr/bin/env bash
# 一键复现入口（T0-1 补齐版）：v1 全部结果表 + v2 探索性复验。
# 用法（项目根）：bash scripts/reproduce.sh <verify|e0|act|fa|e3|e4|e5|e6|stats|v2|v2stats|figures> ...
#   DRY=1 只打印命令不执行。评测可断点续跑（run_eval 按批跳过已完成的局）。
#   OUT   评测输出根（默认 results_repro/，不覆盖随包 results/；设 OUT=results 可直接落回结果树）。
#   训练固定写 checkpoints/（fa 阶段，v1 配方）与 checkpoints/D/（v2 阶段，protocol-v2 配方）。
#   E3/E32/CAL 是 figures 阶段的取数根，默认报告用的 results/{E3,E3_2cpu,CAL2cpu}；
#   单机从零复现时设为 OUT=E3 即可（图目录默认 results/figures）。
#   口径：v1 配方 train_fa_smolvla.py 默认 lr=5e-5、loss 7 维、2000 步（报告附录 A）；
#   v2 配方取自 configs/eval_protocol_v2.yaml 与 queue/done/{A1..A4,30_C_*,40_D_*}。
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
OUT=${OUT:-results_repro}
SEEDS="1000 2000 3000"
SEEDS5="1000 2000 3000 4000 5000"
SUITES="libero_spatial libero_10"
V2="--bs 32 --warmup 200 --val-det --head-mask --workers 8 --lr 5e-6 --new-lr 1e-3 --loss-dims 32 --steps 2000"

run() { echo "+ $*"; [ "${DRY:-0}" = 1 ] || "$@"; }
ev() { run bash scripts/retry.sh python eval/run_eval.py "$@"; }

subset() {  # subset <src_dir> <dst_dir> <max_init> [逗号分隔的种子，缺省=全部]
  local src=$1 dst=$2 hi=$3 seeds=${4:-}
  if [ "${DRY:-0}" = 1 ]; then
    echo "+ subset $src -> $dst (init_state < $hi${seeds:+, seeds $seeds})"; return
  fi
  mkdir -p "$dst"
  python -c 'import csv,sys,pathlib
s,d,hi,seeds=sys.argv[1],pathlib.Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
S={int(x) for x in seeds.split(",")} if seeds else None
rows=list(csv.DictReader(open(pathlib.Path(s)/"episodes.csv",newline="")))
w=csv.DictWriter(open(d/"episodes.csv","w",newline=""),fieldnames=rows[0].keys())
w.writeheader()
w.writerows([r for r in rows if int(r["init_state"])<hi and (S is None or int(r["seed"]) in S)])' \
    "$src" "$dst" "$hi" "$seeds"
}

usage() { sed -n '3,10p' "$0"; }

verify() { run bash scripts/verify_one_episode.sh; }

e0() {  # 底座零样本（4 套件）+ 参照权重
  for s in libero_spatial libero_10 libero_object libero_goal; do ev --suite $s --out $OUT/E0/main_$s; done
  ev --policy reference --suite libero_spatial --out $OUT/E0/reference_libero_spatial
}

act() {  # ACT-L：数据缓存 → 3 个训练种子
  prep
  for seed in $SEEDS; do run python train/train_act_lang.py --seed $seed; done
}

prep() {  # 训练数据缓存 data/act_cache（ACT-L 与 FA 共用）；已存在则跳过
  if [ -f data/act_cache/meta.yaml ]; then echo "+ data/act_cache 已存在，跳过 prep_act_data"; else run python train/prep_act_data.py; fi
}

fa() {  # v1 学习型权重（L0/L1/L2 × 3 种子；表 2/4/5 的 fa_L* 权重，lr 5e-5、7 维损失、2000 步）
  prep
  for m in L0 L1 L2; do
    for seed in $SEEDS; do
      run python train/train_fa_smolvla.py --mode $m --seed $seed --steps 2000 --bs 32 --workers 8 \
        --out checkpoints/fa_${m}_s${seed}
    done
  done
}

e3() {  # {Sync,NA,Skip,ACT-L,Ours} × 2 套件 × {ID,PARA,PERT}，Δ=4；主比较的 Skip/Ours 取 init 0-19
  for cond in id para pert; do
    case $cond in
      id) f="";;
      para) f="--instruction para --split test";;
      pert) f="--perturb --split test";;
    esac
    for suite in $SUITES; do
      for combo in sync:0 na:4 skip:4; do
        meth=${combo%:*}; dd=${combo#*:}
        ep=10; if [ "$meth" = skip ] && [ "$cond" = id ]; then ep=20; fi
        ev --suite $suite --method $meth --delta $dd --seeds $SEEDS --episodes-per-task $ep $f \
          --out $OUT/E3/${meth}_${cond}_$suite
      done
      for seed in $SEEDS; do
        ep=10; if [ "$cond" = id ]; then ep=20; fi
        ev --suite $suite --policy fa --ckpt checkpoints/fa_L2_s$seed/final.pt --method skip --delta 4 \
          --seeds $seed --episodes-per-task $ep $f --out $OUT/E3/ours_s${seed}_${cond}_$suite
      done
      for seed in $SEEDS; do
        ev --suite $suite --policy act --ckpt checkpoints/act_lang_s$seed/final.pt --obs-size 256 --method skip --delta 4 \
          --seeds $seed --episodes-per-task 10 $f --out $OUT/E3/act_s${seed}_${cond}_$suite
      done
    done
  done
}

e4() {  # 延迟扫描（Δ=4 的行在 e3）；Ours 每训练种子跑 Δ=0/2/8
  for suite in $SUITES; do
    for combo in skip:0 skip:2 skip:8 na:2 na:8; do
      meth=${combo%:*}; dd=${combo#*:}
      ev --suite $suite --method $meth --delta $dd --seeds $SEEDS --episodes-per-task 10 \
        --out $OUT/E4/${meth}_d${dd}_$suite
    done
    for seed in $SEEDS; do
      for dd in 0 2 8; do
        ev --suite $suite --policy fa --ckpt checkpoints/fa_L2_s$seed/final.pt --method skip --delta $dd \
          --seeds $seed --episodes-per-task 10 --out $OUT/E4/ours_s${seed}_d${dd}_$suite
      done
    done
  done
}

e5() {  # 消融阶梯：L0/L1（3 个训练种子）+ 免训练 A2（skip/na），Δ=4
  for suite in $SUITES; do
    for seed in $SEEDS; do
      for m in L0 L1; do
        case $m in L0) low=l0;; L1) low=l1;; esac
        ev --suite $suite --policy fa --ckpt checkpoints/fa_${m}_s${seed}/final.pt --method skip --delta 4 \
          --seeds $seed --episodes-per-task 10 --out $OUT/E5/${low}_s${seed}_skip4_$suite
      done
    done
    for m in skip na; do
      ev --suite $suite --method $m --delta 4 --extrap --seeds $SEEDS --episodes-per-task 10 \
        --out $OUT/E5/a2_${m}4_$suite
    done
  done
}

e6() {  # 单环境延迟（T1d 口径：种子 1000/2000 × 初态 0/1，前 20 次为冷启动）+ Ours 步数回测
  run python policy_server/latency_bench.py --seeds 1000 2000 --inits 0 1 --cold-n 20 --out $OUT/E6/main_ns10
  for n in 10 5 3; do
    run python policy_server/latency_bench.py --policy fa --ckpt checkpoints/fa_L2_s1000/final.pt --num-steps $n \
      --seeds 1000 2000 --inits 0 1 --cold-n 20 --out $OUT/E6/ours_ns$n
  done
  run python policy_server/latency_bench.py --policy act --ckpt checkpoints/act_lang_s1000/final.pt --out $OUT/E6/act_s1000
  for seed in $SEEDS; do
    for n in 10 5 3; do
      for suite in $SUITES; do
        ev --policy fa --ckpt checkpoints/fa_L2_s$seed/final.pt --seeds $seed --suite $suite --method skip --delta 4 \
          --num-steps $n --video 0 --out $OUT/E6_steps/ours_s${seed}_ns${n}_$suite
      done
    done
  done
}

stats() {  # v1 配对统计：主比较用 init 0-19（600/套件），其余格显式取 init 0-9（300/套件）子集
  local d=$OUT/E3 sub=$OUT/_subset
  local skip10=() ours10=() ours600=() skip600=() sync=() na=() act=()
  for suite in $SUITES; do
    subset "$d/skip_id_$suite" "$sub/skip_id_$suite" 10
    skip10+=("$sub/skip_id_$suite"); skip600+=("$d/skip_id_$suite")
    sync+=("$d/sync_id_$suite"); na+=("$d/na_id_$suite")
    for seed in $SEEDS; do
      subset "$d/ours_s${seed}_id_$suite" "$sub/ours_s${seed}_id_$suite" 10
      ours10+=("$sub/ours_s${seed}_id_$suite"); ours600+=("$d/ours_s${seed}_id_$suite")
      act+=("$d/act_s${seed}_id_$suite")
    done
  done
  echo "== 主比较（init 0-19，600 局/套件）：Ours − Skip"
  run python eval/aggregate.py --run "ours=${ours600[0]}" "${ours600[@]:1}" \
    --run "skip=${skip600[0]}" "${skip600[@]:1}" --pair ours:skip
  run python eval/aggregate.py --run "ours=${ours600[0]}" "${ours600[@]:1}" \
    --run "skip=${skip600[0]}" "${skip600[@]:1}" --pair ours:skip --metric d2a
  echo "== 其余格（init 0-9，300 局/套件）：NA/Skip/Sync/ACT-L/Ours 配对"
  run python eval/aggregate.py --run "sync=${sync[0]}" "${sync[@]:1}" --run "na=${na[0]}" "${na[@]:1}" \
    --run "skip=${skip10[0]}" "${skip10[@]:1}" --run "act=${act[0]}" "${act[@]:1}" \
    --run "ours=${ours10[0]}" "${ours10[@]:1}" \
    --pair na:sync --pair skip:na --pair skip:sync --pair ours:skip --pair act:skip
  echo "== E4 延迟扫描（Skip−Sync / Skip−NA / Ours−Skip；Δ=4 取 init 0-9 子集）"
  local s0=() s2=() s8=() n2=() n8=() o0=() o2=() o8=()
  for suite in $SUITES; do
    s0+=("$OUT/E4/skip_d0_$suite"); s2+=("$OUT/E4/skip_d2_$suite"); s8+=("$OUT/E4/skip_d8_$suite")
    n2+=("$OUT/E4/na_d2_$suite"); n8+=("$OUT/E4/na_d8_$suite")
    for seed in $SEEDS; do
      o0+=("$OUT/E4/ours_s${seed}_d0_$suite"); o2+=("$OUT/E4/ours_s${seed}_d2_$suite")
      o8+=("$OUT/E4/ours_s${seed}_d8_$suite")
    done
  done
  run python eval/aggregate.py --run "skip=${s0[0]}" "${s0[@]:1}" --run "sync=${sync[0]}" "${sync[@]:1}" --pair skip:sync
  run python eval/aggregate.py --run "skip=${s2[0]}" "${s2[@]:1}" --run "sync=${sync[0]}" "${sync[@]:1}" --pair skip:sync
  run python eval/aggregate.py --run "skip=${s8[0]}" "${s8[@]:1}" --run "sync=${sync[0]}" "${sync[@]:1}" --pair skip:sync
  run python eval/aggregate.py --run "skip=${s2[0]}" "${s2[@]:1}" --run "na=${n2[0]}" "${n2[@]:1}" --pair skip:na
  run python eval/aggregate.py --run "skip=${s8[0]}" "${s8[@]:1}" --run "na=${n8[0]}" "${n8[@]:1}" --pair skip:na
  run python eval/aggregate.py --run "ours=${o0[0]}" "${o0[@]:1}" --run "skip=${s0[0]}" "${s0[@]:1}" --pair ours:skip
  run python eval/aggregate.py --run "ours=${o2[0]}" "${o2[@]:1}" --run "skip=${s2[0]}" "${s2[@]:1}" --pair ours:skip
  run python eval/aggregate.py --run "ours=${o8[0]}" "${o8[@]:1}" --run "skip=${s8[0]}" "${s8[@]:1}" --pair ours:skip
  run python eval/aggregate.py --run "ours=${ours10[0]}" "${ours10[@]:1}" --run "skip=${skip10[0]}" "${skip10[@]:1}" --pair ours:skip
  echo "== E5 消融阶梯（对 Skip，Δ=4）"
  local l0=() l1=() a2s=() a2n=()
  for suite in $SUITES; do
    a2s+=("$OUT/E5/a2_skip4_$suite"); a2n+=("$OUT/E5/a2_na4_$suite")
    for seed in $SEEDS; do l0+=("$OUT/E5/l0_s${seed}_skip4_$suite"); l1+=("$OUT/E5/l1_s${seed}_skip4_$suite"); done
  done
  run python eval/aggregate.py --run "l0=${l0[0]}" "${l0[@]:1}" --run "l1=${l1[0]}" "${l1[@]:1}" \
    --run "a2=${a2s[0]}" "${a2s[@]:1}" --run "skip=${skip10[0]}" "${skip10[@]:1}" \
    --pair l0:skip --pair l1:skip --pair a2:skip
  run python eval/aggregate.py --run "a2=${a2s[0]}" "${a2s[@]:1}" --run "a2na=${a2n[0]}" "${a2n[@]:1}" \
    --run "skip=${skip10[0]}" "${skip10[@]:1}" --pair a2:skip
}

v2() {  # protocol-v2：Stage D 11 个 run + Stage E 主比较族（Δ4/Δ8 各约 3000 局）与阶梯
  prep
  for seed in $SEEDS5; do
    run python train/train_fa_smolvla.py --mode L2 --seed $seed $V2 --out checkpoints/D/L2a_s$seed
  done
  for m in L0 L1; do
    for seed in $SEEDS; do
      run python train/train_fa_smolvla.py --mode $m --seed $seed $V2 --out checkpoints/D/${m}_s${seed}
    done
  done
  for seed in $SEEDS5; do
    for suite in $SUITES; do
      for dd in 4 8; do
        ev --init-start 0 --episodes-per-task 30 --seeds $seed --method skip --delta $dd --suite $suite \
          --policy fa --ckpt checkpoints/D/L2a_s$seed/final.pt --out $OUT/E/main_Ours_d${dd}_${suite}_s${seed}
        ev --init-start 0 --episodes-per-task 30 --seeds $seed --method skip --delta $dd --suite $suite \
          --out $OUT/E/main_Skip_d${dd}_${suite}_s${seed}
      done
    done
  done
  for m in L0 L1; do
    for seed in $SEEDS; do
      for suite in $SUITES; do
        ev --init-start 0 --episodes-per-task 10 --seeds $seed --method skip --delta 4 --suite $suite \
          --policy fa --ckpt checkpoints/D/${m}_s${seed}/final.pt --out $OUT/E/ladder_${m}_d4_${suite}_s${seed}
      done
    done
  done
}

v2stats() {  # v2 主比较与阶梯：agg_E.py 出报告用的分层自助、Holm 判定（α=0.025 主口径、0.05 披露）与阶梯；aggregate.py 为逐套件交叉核对
  local d=$OUT/E sub=$OUT/_subset
  echo "+ python eval/agg_E.py $d --alpha 0.025,0.05 > $d/agg_E.txt"
  [ "${DRY:-0}" = 1 ] || python eval/agg_E.py "$d" --alpha 0.025,0.05 > "$d/agg_E.txt"
  echo "+ python eval/supp_E.py $d > $d/supp_E.txt   # 平滑度，需 actions/*.npz"
  [ "${DRY:-0}" = 1 ] || { ls "$d"/main_Ours_d4_libero_10_s1000/actions/*.npz >/dev/null 2>&1 && python eval/supp_E.py "$d" > "$d/supp_E.txt" || echo "  跳过 supp_E：$d 下无 actions（只在 2cpu）"; }
  for dd in 4 8; do
    local ours=() skip=()
    for suite in $SUITES; do
      for seed in $SEEDS5; do
        ours+=("$d/main_Ours_d${dd}_${suite}_s${seed}"); skip+=("$d/main_Skip_d${dd}_${suite}_s${seed}")
      done
    done
    echo "== v2 主比较 Δ=$dd：Ours − Skip"
    run python eval/aggregate.py --run "ours=${ours[0]}" "${ours[@]:1}" \
      --run "skip=${skip[0]}" "${skip[@]:1}" --pair ours:skip
  done
  echo "== v2 阶梯（init 0-9 × 种子 1000-3000；Ours/Skip 取主比较 Δ4 子集）"
  local l0=() l1=() ouro=() skp=()
  for suite in $SUITES; do
    for seed in $SEEDS; do
      l0+=("$d/ladder_L0_d4_${suite}_s${seed}"); l1+=("$d/ladder_L1_d4_${suite}_s${seed}")
      subset "$d/main_Ours_d4_${suite}_s${seed}" "$sub/v2ours_d4_${suite}_s${seed}" 10 "$seed"
      subset "$d/main_Skip_d4_${suite}_s${seed}" "$sub/v2skip_d4_${suite}_s${seed}" 10 "$seed"
      ouro+=("$sub/v2ours_d4_${suite}_s${seed}"); skp+=("$sub/v2skip_d4_${suite}_s${seed}")
    done
  done
  run python eval/aggregate.py --run "l0=${l0[0]}" "${l0[@]:1}" --run "l1=${l1[0]}" "${l1[@]:1}" \
    --run "ours=${ouro[0]}" "${ouro[@]:1}" --run "skip=${skp[0]}" "${skp[@]:1}" \
    --pair l0:skip --pair l1:skip --pair ours:skip
}

figures() {  # 报告图/视频/清单；取数根默认随包 results/（单机复现时 E3=$OUT/E3 E32= E32=... 自行改）
  local E3=${E3:-results/E3} E32=${E32:-results/E3_2cpu} CAL=${CAL:-results/CAL2cpu} FIG=${FIG:-results/figures}
  run python eval/make_figures.py --out "$FIG"
  run python eval/make_checklist.py
  run python eval/make_media.py --root "$E3" --cond id --a na --b skip --cases spatial:0 spatial:4 long:1 --out "$FIG"
  run python eval/make_media.py --root "$E3" --cond id --a skip --b none --cases long:0 long:7 --out "$FIG"
  run python eval/make_media.py --root "$E32" --root-b "$CAL" --cond id --a ours --b skip --cases spatial:6 --out "$FIG"
  run python eval/make_media.py --root "$E32" --cond para --a ours --b skip --cases long:7 --out "$FIG"
  run python eval/make_media.py --root "$E32" --cond para --a skip --b ours --cases long:9 --out "$FIG"
  run python eval/make_media.py --root "$E32" --cond pert --a skip --b ours --cases long:0 --out "$FIG"
}

[ $# -gt 0 ] || { usage; exit 2; }
for stage in "$@"; do
  case $stage in
    verify|e0|act|fa|e3|e4|e5|e6|stats|v2|v2stats|figures) ;;
    *) echo "未知阶段: $stage"; usage; exit 2;;
  esac
done
for stage in "$@"; do "$stage"; done