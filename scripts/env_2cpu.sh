#!/usr/bin/env bash
# 保留说明（T09）：scripts/env.sh 已按平台分支，无 /usr/lib/wsl/lib 时走原生 Linux 分支，已覆盖本文件的
# EGL/LD_LIBRARY_PATH 设置。本文件保留作兼容（scripts/prun.sh 仍 source 它），新脚本请直接用 scripts/env.sh。
# 2cpu（Rocky 9.9 + NVIDIA 原生驱动 620.70.10）专用环境变量。
# 与 scripts/env.sh 的差别：这里不需要 WSL2 的 d3d12/GALLIUM/ld 路径，EGL 直接由系统 NVIDIA libEGL 提供。
# 实测（本机）：EGL_VENDOR=NVIDIA，EGL_VERSION=1.5，GL_RENDERER="NVIDIA RTX PRO 5000 72GB Blackwell/PCIe/SSE2"，
# GL_VERSION=4.6.0 NVIDIA 620.70.10 —— 不是 llvmpipe。
# 用法：source scripts/env_2cpu.sh；评测/训练前另设 HF_HUB_OFFLINE=1（权重已缓存到 $HF_HOME）。
export PROJ=${PROJ:-/root/projects/vla-hw3}
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PATH=$PROJ/.env/bin:$PATH
export HF_HOME=${HF_HOME:-$PROJ/hf_cache}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
# conda env 的共享库（ffmpeg/torchcodec 等）；不含 WSL 的 /usr/lib/wsl/lib。
# 注意：.env/lib 自带 libEGL.so.1（libglvnd），实测放在 LD_LIBRARY_PATH 最前仍解析到 NVIDIA，不会落到 llvmpipe。
export LD_LIBRARY_PATH=$PROJ/.env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
