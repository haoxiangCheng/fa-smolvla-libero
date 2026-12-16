# 所有训练/评测前 source 本文件（queue_run.sh 已自动 source）。
# 平台分支（R2，T06 坑 7）：有 /usr/lib/wsl/lib 视为 WSL2，走 mesa d3d12 设置；否则按原生 Linux + NVIDIA 驱动处理。
# WSL2 无 NVIDIA 原生 EGL：EGL 经 mesa 渲染，必须显式指定 d3d12 才走 RTX 5080；
# 不设置时默认落到 llvmpipe（CPU 软渲染）。实测：LIBERO 双相机 256x256，d3d12 15.2 步/s，llvmpipe 12.0 步/s。
# PROJ 默认取本文件所在仓库根（随包解压到任意目录都可用）；可用环境变量覆盖。
export PROJ=${PROJ:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
if [ -d /usr/lib/wsl/lib ]; then
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
  export GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
  export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  export PATH=$PROJ/.env/bin:$PATH:/usr/lib/wsl/lib
  export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
else
  # 原生 Linux（2cpu：Rocky 9.9 + NVIDIA 620.70.10 实测）：不设 GALLIUM_DRIVER/MESA_D3D12_*（WSL 专用），
  # EGL 直接用系统 NVIDIA libEGL。.env/lib 自带 libEGL.so.1（libglvnd），实测放最前仍解析到 NVIDIA，
  # 不落 llvmpipe；实测 EGL_VENDOR=NVIDIA，GL_RENDERER="NVIDIA RTX PRO 5000 72GB Blackwell/PCIe/SSE2"。
  # 细节与实测记录见 scripts/env_2cpu.sh（内容与本分支重叠，保留作兼容）。
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
  export LD_LIBRARY_PATH=$PROJ/.env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  export PATH=$PROJ/.env/bin:$PATH
  export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
  # 原生机权重/数据集放仓库内（与 scripts/env_2cpu.sh 一致）；WSL 分支保持不设，沿用 ~/.cache/huggingface
  export HF_HOME=${HF_HOME:-$PROJ/hf_cache}
  export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
fi
