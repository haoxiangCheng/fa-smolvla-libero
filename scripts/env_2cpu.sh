#!/usr/bin/env bash
# prun.sh 使用的原生 Linux 环境。
export PROJ=${PROJ:-/root/projects/vla-hw3}
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PATH=$PROJ/.env/bin:$PATH
export HF_HOME=${HF_HOME:-$PROJ/hf_cache}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
export LD_LIBRARY_PATH=$PROJ/.env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
