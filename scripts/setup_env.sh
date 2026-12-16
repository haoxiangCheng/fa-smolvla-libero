#!/usr/bin/env bash
# VLA 作业环境安装脚本（无 sudo）。只装环境与下载权重/数据，不跑实验。
# 用法（项目根）：bash scripts/setup_env.sh   （日志：logs/setup_env.log）
# 平台：lab-wsl（WSL2）与 2cpu（Rocky 9.9，原生 Linux）通用；EGL 分支见 scripts/env.sh。
#
# 约定（R2 / T06 踩坑清单，见 README「已知环境坑」）：
#   0) 前置必须自备 micromamba 与 uv（本脚本不 sudo、不 dnf、不自动装系统包；缺了只给提示）。
#   1) 依赖版本以 requirements.lock.txt 为准，本脚本不再重写锁文件（原第 4 步 freeze 已删）。
#      需要重新生成时设 REGEN_LOCK=1，输出 requirements.lock.new.txt，人工 diff 后再替换。
#   2) 锁文件里 packaging/pip 两行是 conda 自带包被 freeze 出的 file:/// 本地构建路径（147 行里的 2 行），
#      uv 无法解析，安装前过滤掉；其余 145 行按锁版本装。
#   3) hf-mirror 会瞬时 502/限流，所有下载走 5 次指数退避重试；镜像地址用 HF_ENDPOINT 覆盖。
#   4) hf-libero wheel 不含 LIBERO 场景/物体资产，需另下 lerobot/libero-assets 放进包内 assets 目录
#      （get_assets_path() 先找包内路径；自动下载失败会被 except 吞掉，之后深层报 scenes/*.xml 缺失）。
#   5) HF_HOME 可由环境变量覆盖；lab-wsl 默认 ~/.cache/huggingface（已有 51G 缓存），
#      2cpu 建议 HF_HOME=$PROJ/hf_cache（见 scripts/env_2cpu.sh）。
set -euo pipefail
PROJ=${PROJ:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}   # 默认本脚本所在仓库根
ENV=$PROJ/.env
LEROBOT_VER=0.7.1
TORCH_INDEX=https://download.pytorch.org/whl/cu128
PYPI=https://pypi.tuna.tsinghua.edu.cn/simple
CONDA=https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
LOCK=$PROJ/requirements.lock.txt
if [ -z "${HF_HOME:-}" ]; then   # 默认与 env.sh 各平台分支一致：WSL 用 ~/.cache/huggingface，原生机用仓库内 hf_cache
  if [ -d /usr/lib/wsl/lib ]; then HF_HOME=$HOME/.cache/huggingface; else HF_HOME=$PROJ/hf_cache; fi
fi
export HF_HOME
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DISABLE_XET=1   # transfer/xet 在镜像上不稳，走普通 HTTP
cd "$PROJ"
mkdir -p logs

retry() {  # 5 次指数退避（5,10,20,40s）：hf-mirror 瞬时 502/限流，裸跑会让整仓失败
  local n=0 delay=5
  until "$@"; do
    n=$((n + 1))
    if [ "$n" -ge 5 ]; then echo "重试 5 次仍失败：$*" >&2; return 1; fi
    echo "  第 $n 次失败，${delay}s 后重试：$*" >&2
    sleep "$delay"; delay=$((delay * 2))
  done
}

echo "[0/6] 前置检查：micromamba、uv（不自带则提示，不自动安装）"
miss=0
for t in micromamba uv; do
  if command -v "$t" >/dev/null 2>&1; then
    echo "  $t = $(command -v "$t")"
  else
    echo "  缺少 $t：请自行安装（micromamba 静态二进制或 conda-forge 包；uv 可 pip 装或从 .env/bin 取），并加入 PATH" >&2
    miss=1
  fi
done
if [ "$miss" = 1 ]; then
  echo "前置不满足，退出。参考：micromamba 可从 $CONDA 取 conda 包后 chmod +x；uv 可用 .env/bin/uv。" >&2
  exit 2
fi
UV=$(command -v uv)

echo "[1/6] micromamba env：python3.12 + ffmpeg>=6,<8（torchcodec 依赖 FFmpeg 共享库）"
if [ ! -x "$ENV/bin/python" ]; then
  micromamba create -y -p "$ENV" -c "$CONDA" python=3.12 "ffmpeg>=6,<8"
fi
PY=$ENV/bin/python
if [ -x "$ENV/bin/uv" ]; then UV=$ENV/bin/uv; fi   # 环境内 uv 优先，避免 PATH 里版本冲突
echo "  python: $($PY -V 2>&1)"

echo "[2/6] 依赖：按 requirements.lock.txt 安装（不重写锁文件）"
FILTERED=$(mktemp -t req.XXXXXX.txt)
trap 'rm -f "$FILTERED"' EXIT
grep -vE '^(packaging|pip) @ file:///' "$LOCK" > "$FILTERED"
echo "  锁文件 $(wc -l < "$LOCK") 行 → 过滤 conda file:/// 两行后 $(wc -l < "$FILTERED") 行"
grep -nE '^(packaging|pip) @' "$LOCK" | sed 's/^/  过滤: /' || true
retry "$UV" pip install --python "$PY" \
  --index-url "$PYPI" --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match \
  -r "$FILTERED"

echo "[3/6] 一致性检查（torch/lerobot/imageio 版本）"
"$PY" - <<'EOF'
import lerobot, torch
print("  torch", torch.__version__, "cuda", torch.cuda.is_available())
print("  lerobot", getattr(lerobot, "__version__", "?"), "（期望 0.7.1）")
import imageio, imageio_ffmpeg  # noqa: F401  eval/run_eval.py 存视频用
print("  imageio ok")
EOF

echo "[4/6] 下载基座/辅助权重与 LIBERO 数据集（HF_HOME=$HF_HOME，HF_ENDPOINT=$HF_ENDPOINT）"
hfc() { if [ -x "$ENV/bin/hf" ]; then "$ENV/bin/hf" "$@"; else "$ENV/bin/huggingface-cli" "$@"; fi; }
dl() { retry hfc download "$@"; }
dl lerobot/smolvla_base || true
dl lerobot/smolvla_libero                       # v2 主底座（450M，16 层 VLM，expert 0.75）
dl --repo-type dataset lerobot/libero --revision a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4   # 训练集（固定版本，与 train/prep_act_data.py 一致）
dl HuggingFaceTB/SmolVLM2-500M-Video-Instruct   # lerobot 版 config.vlm_model_name
dl openai/clip-vit-base-patch32                 # 评测/训练侧 CLIP 文本编码（clean 环境缺它会在评测阶段失败）
# 以下 3 个是 v1 时期的旧仓库，仅供溯源；镜像上可能已下线，失败只告警不中断
dl HuggingFaceVLA/smolvla_libero || echo "  WARN 跳过 HuggingFaceVLA/smolvla_libero（v1 旧仓库）"
dl --repo-type dataset HuggingFaceVLA/libero || echo "  WARN 跳过 HuggingFaceVLA/libero（v1 旧仓库）"
dl HuggingFaceTB/SmolVLM2-500M-Instruct || echo "  WARN 跳过 SmolVLM2-500M-Instruct（v1 旧仓库）"

echo "[5/6] LIBERO assets（hf-libero wheel 不含，必须另装到包内 assets 目录）"
DEST=$ENV/lib/python3.12/site-packages/libero/libero/assets
mkdir -p "$DEST"
dl lerobot/libero-assets --repo-type dataset --local-dir "$DEST"
"$PY" - <<'EOF'
import os
from libero.libero import get_assets_path
p = get_assets_path()
print("  assets =", p)
scene = os.path.join(p, "scenes", "libero_tabletop_base_style.xml")
print("  scenes/libero_tabletop_base_style.xml =", os.path.exists(scene))
assert os.path.exists(scene), "assets 未就位"
EOF

echo "[6/6] 可选：重新生成锁文件（只写新文件，不覆盖）"
if [ "${REGEN_LOCK:-0}" = 1 ]; then
  "$UV" pip freeze --python "$PY" > requirements.lock.new.txt
  echo "  已写 requirements.lock.new.txt（$(wc -l < requirements.lock.new.txt) 行），人工 diff 后再替换 requirements.lock.txt"
fi
echo SETUP_DONE
