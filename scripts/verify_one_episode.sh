#!/usr/bin/env bash
# 1 局复核：bash scripts/verify_one_episode.sh [suite] [task_id] [seed]
set -euo pipefail
cd "$(dirname "$0")/.."; source scripts/env.sh; export HF_HUB_OFFLINE=1
suite=${1:-libero_spatial}; tid=${2:-0}; seed=${3:-1000}
out=results/verify/${suite}_t${tid}_s${seed}; rm -rf "$out"
python eval/run_eval.py --suite "$suite" --task-ids "$tid" --seeds "$seed" --episodes-per-task 1 --n-envs 1 --video 1 --out "$out"
tail -n 1 "$out/episodes.csv"; ls "$out/videos"
