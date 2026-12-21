# WSL2 使用 Mesa D3D12，原生 Linux 使用 NVIDIA EGL。
export PROJ=${PROJ:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
if [ -d /usr/lib/wsl/lib ]; then
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
  export GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
  export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  export PATH=$PROJ/.env/bin:$PATH:/usr/lib/wsl/lib
  export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
else
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
  export LD_LIBRARY_PATH=$PROJ/.env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  export PATH=$PROJ/.env/bin:$PATH
  export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
  # 原生机权重/数据集放仓库内（与 scripts/env_2cpu.sh 一致）；WSL 分支保持不设，沿用 ~/.cache/huggingface
  export HF_HOME=${HF_HOME:-$PROJ/hf_cache}
  export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
fi
