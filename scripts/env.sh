# 所有训练/评测前 source 本文件（queue_run.sh 已自动 source）。
# WSL2 无 NVIDIA 原生 EGL：EGL 经 mesa 渲染，必须显式指定 d3d12 才走 RTX 5080；
# 不设置时默认落到 llvmpipe（CPU 软渲染）。实测：LIBERO 双相机 256x256，d3d12 15.2 步/s，llvmpipe 12.0 步/s。
export PROJ=$HOME/projects/vla-hw3
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
export LD_LIBRARY_PATH=/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=$PROJ/.env/bin:$PATH:/usr/lib/wsl/lib
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
