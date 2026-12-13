#!/usr/bin/env bash
# VLA 作业环境安装脚本（lab-wsl，无 sudo）。只装环境与下载权重/数据，不跑实验。
# 用法：bash scripts/setup_env.sh  （日志写 logs/setup_env.log）
set -euo pipefail
PROJ=${PROJ:-$HOME/projects/vla-hw3}
ENV=$PROJ/.env
LEROBOT_VER=0.7.1
TORCH_INDEX=https://download.pytorch.org/whl/cu128
cd "$PROJ"
mkdir -p logs

echo "[1/5] micromamba env: python3.12 + ffmpeg7 (torchcodec 依赖 FFmpeg 共享库，系统无 sudo 只能走 conda-forge)"
if [ ! -x "$ENV/bin/python" ]; then
  micromamba create -y -p "$ENV" -c conda-forge python=3.12 "ffmpeg>=6,<8"
fi
PY=$ENV/bin/python

echo "[2/5] torch (cu128，Blackwell sm_120 需要 >=2.7)"
uv pip install --python "$PY" --index-url "$TORCH_INDEX" "torch>=2.7,<2.16" "torchvision>=0.22,<0.30"

echo "[3/5] lerobot[smolvla,libero]==$LEROBOT_VER（其余包走清华镜像，torch 已满足则不重装）"
uv pip install --python "$PY" "lerobot[smolvla,libero]==$LEROBOT_VER" \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match

echo "[4/5] 冻结依赖"
uv pip install --python "$PY" imageio imageio-ffmpeg   # eval/run_eval.py 存视频用
uv pip freeze --python "$PY" > requirements.lock.txt

echo "[5/5] 下载基座权重与 LIBERO 数据集到 HF 缓存"
export HF_HUB_ENABLE_HF_TRANSFER=0
"$ENV/bin/hf" download HuggingFaceVLA/smolvla_libero || "$ENV/bin/huggingface-cli" download HuggingFaceVLA/smolvla_libero
"$ENV/bin/hf" download lerobot/smolvla_base || true
"$ENV/bin/hf" download --repo-type dataset HuggingFaceVLA/libero || "$ENV/bin/huggingface-cli" download --repo-type dataset HuggingFaceVLA/libero
"$ENV/bin/hf" download HuggingFaceTB/SmolVLM2-500M-Instruct
echo SETUP_DONE
# v2（采纳评审）：主实验底座改为 lerobot/smolvla_libero（450M，16 层 VLM，expert 0.75，训练集 lerobot/libero）
"$ENV/bin/hf" download lerobot/smolvla_libero
"$ENV/bin/hf" download --repo-type dataset lerobot/libero
"$ENV/bin/hf" download HuggingFaceTB/SmolVLM2-500M-Video-Instruct   # lerobot 版 config.vlm_model_name
echo SETUP_V2_DONE
