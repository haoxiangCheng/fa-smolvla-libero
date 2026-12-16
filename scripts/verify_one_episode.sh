#!/usr/bin/env bash
# 三局复核（共用同一套底座权重，每局约 30–45s）：
#   1) native   —— 底座无延迟参考（原脚本唯一的一局）
#   2) sync Δ=0 —— 底座同步执行，Δ=0 不发请求的对照
#   3) Ours     —— fa L2 s1000，Δ=4、skip 时序；--ckpt 由 load_ckpt 自带 attach，勿再手动调 attach
# 用法（项目根）：bash scripts/verify_one_episode.sh [suite] [task_id] [seed]
#   OUT=results/verify_2cpu     改输出根（2cpu 机验证用，默认 results/verify）
#   FA_CKPT=<路径>  改 Ours 权重。默认先找仓库内 checkpoints/fa_L2_s1000/final.pt，
#   找不到再找提交包布局的 ../weights/fa_L2_s1000.pt（code/ 与 weights/ 同级），二者内容相同
set -euo pipefail
cd "$(dirname "$0")/.."; source scripts/env.sh; export HF_HUB_OFFLINE=1
suite=${1:-libero_spatial}; tid=${2:-0}; seed=${3:-1000}
OUT=${OUT:-results/verify}
if [ -z "${FA_CKPT:-}" ]; then
  FA_CKPT=checkpoints/fa_L2_s1000/final.pt
  [ -f "$FA_CKPT" ] || FA_CKPT=../weights/fa_L2_s1000.pt
fi
[ -f "$FA_CKPT" ] || { echo "缺 Ours 权重 $FA_CKPT（可用 FA_CKPT= 指定）" >&2; exit 1; }

one() {  # 名字 + run_eval 参数
  local name=$1; shift
  local out=$OUT/${suite}_t${tid}_s${seed}_$name
  rm -rf "$out"
  echo "== $name: $* =="
  python eval/run_eval.py --suite "$suite" --task-ids "$tid" --seeds "$seed" \
    --episodes-per-task 1 --n-envs 1 --video 1 --out "$out" "$@"
  tail -n 1 "$out/episodes.csv"; ls "$out/videos"
}

one native --method native
one sync   --method sync --delta 0
# S3 学习型方法按 Skip 时序部署（Δ=0 即同步），init 从 0 起，与协议初态划分一致
one fa --policy fa --ckpt "$FA_CKPT" --method skip --delta 4 --init-start 0
echo VERIFY_DONE
