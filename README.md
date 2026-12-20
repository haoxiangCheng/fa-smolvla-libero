# FA-SmolVLA：推理延迟下的在途动作条件化（课程作业，赛道 A）

> 公开代码仓库：https://github.com/haoxiangCheng/fa-smolvla-libero  
> 公开权重与动作轨迹（GitHub Release `v1.0-weights`）：https://github.com/haoxiangCheng/fa-smolvla-libero/releases/tag/v1.0-weights

## 复现部分与自主部分

| 类别 | 内容 |
|---|---|
| 复现 | LeRobot 0.7.1、SmolVLA（`lerobot/smolvla_libero@1611e7b`，Apache-2.0）、LIBERO、ACT 原实现 |
| 自主 | 异步执行器与评测协议、PARA/PERT 扰动、运动学状态外推、L0/L1/L2 学习型方法、ACT 语言条件化、延迟测量、配对统计与出图 |

## 目录

```
configs/        评测协议、改写指令模板、外推增益
train/          ACT-L 数据缓存与训练、FA 补丁（fa_smolvla.py）与训练脚本；单测 train/tests/
eval/           评测入口、异步执行器、扰动、统计、出图、评测清单
policy_server/  单环境闭环推理与延迟测量
scripts/        环境安装、复现入口、队列与监控、打包
results/        逐局记录（episodes.csv）与配对统计
checkpoints/    权重与训练日志
```

## 复现流程（环境 → 数据/权重 → verify → reproduce）

```bash
# 1) 环境：自备 micromamba 与 uv（无需 sudo），装 .env/、按锁文件装依赖
PROJ=$PWD bash scripts/setup_env.sh          # 日志 logs/setup_env.log；版本以 requirements.lock.txt 为准
# 2) 数据/权重：setup_env.sh 已把基座/数据集/LIBERO assets 下到 HF 缓存；自有权重见下节
# 3) verify：3 局复核（底座 native、底座 sync Δ=0、Ours fa L2 Δ4）
bash scripts/verify_one_episode.sh           # 输出 results/verify/；每局约 30–45s
# 4) reproduce：全流程分阶段（结果写 results_repro/，不覆盖随包 results/）
bash scripts/reproduce.sh e0 act fa         # 阶段可多个、空格分隔；全部阶段：verify e0 act fa e3 e4 e5 e6 stats v2 v2stats figures
DRY=1 bash scripts/reproduce.sh e3           # 只打印命令
```

`scripts/env.sh` 按平台分支：有 `/usr/lib/wsl/lib` 走 WSL2 的 `GALLIUM_DRIVER=d3d12`；否则按原生 Linux + NVIDIA 驱动
处理（不设 GALLIUM/MESA 变量，EGL 直接用系统 libEGL）。两个分支的 `PROJ` 默认都取脚本所在仓库根（解压到任意目录均可），可用环境变量覆盖。`verify_one_episode.sh` 可用 `OUT=` 改输出根、`FA_CKPT=` 改 Ours 权重路径（2cpu 验证写
`results/verify_2cpu/`）。

## 已知环境坑（2cpu 从零重建实测，T06）

1. `micromamba`/`uv` 未必预装，系统 python 可能无 pip；`setup_env.sh` 只做前置检查并提示，不自动 sudo/dnf。
2. GitHub 可达性不稳，micromamba 静态二进制改从 conda-forge 镜像取；分发格式是裸二进制（不是 tar.bz2），下载后 `chmod +x`。
3. `requirements.lock.txt` 里 `packaging`/`pip` 两行带 conda 的 `file:///` 本地路径，uv 装不了，安装前过滤这 2 行（147→145）。
4. hf-mirror 会瞬时 502/限流，下载需 5 次指数退避重试；镜像用 `HF_ENDPOINT` 覆盖。
5. `hf-libero` wheel 不含 LIBERO assets，须另下 `lerobot/libero-assets` 放进包内 `assets`，否则报 `scenes/*.xml` 缺失。
6. 缓存路径分裂：LeRobot 自己的 `~/.cache/huggingface/lerobot/hub` 与 `HF_HOME` 不是一处，脚本要显式指定。
7. `scripts/env.sh` 原为 WSL 专用；原生 Linux 照搬会误导 EGL（现按平台分支，另保留 `scripts/env_2cpu.sh`）。
8. 后台任务被 kill 后残留 `curl` 仍占目标文件，重跑会报「文本文件忙」，确认是自己的进程再杀。

## 数据与权重

| 权重 | 仓库路径 | 包内路径 | 说明 |
|---|---|---|---|
| Ours L2 主权重（种子 1000） | `checkpoints/fa_L2_s1000/final.pt` | `weights/fa_L2_s1000.pt`（随邮件包） | 底座 + L2 补丁，约 198 MB；同目录 `train_log.csv` 是训练曲线数据 |
| Ours L2 其余种子（2000/3000） | `checkpoints/fa_L2_s{2000,3000}/final.pt` | [GitHub Release `v1.0-weights`](https://github.com/haoxiangCheng/fa-smolvla-libero/releases/tag/v1.0-weights) | 每个约 198 MB，下载后放 `../weights/` 即可评测 |
| ACT-L（3 种子） | `checkpoints/act_lang_s{1000,2000,3000}/final.pt` | [GitHub Release `v1.0-weights`](https://github.com/haoxiangCheng/fa-smolvla-libero/releases/tag/v1.0-weights) | 50k 步，每个约 199 MB |
| 逐局动作轨迹（复算表 11 用） | `results/**/actions/*.npz` | `actions_npz.tar.gz`（[GitHub Release `v1.0-weights`](https://github.com/haoxiangCheng/fa-smolvla-libero/releases/tag/v1.0-weights)） | 约 276 MB，在 `code/` 根目录解压即可运行 `eval/supp_stats.py` |
| L0/L1 | `checkpoints/fa_L{0,1}_s*/final.pt` | 不随包 | 消融用；训练日志同样有 `train_log.csv` |
| 基座 | 不提交 | — | `lerobot/smolvla_libero`，从 Hugging Face 下载（setup_env.sh） |

权重加载：`--policy fa --ckpt <权重>`，`train/fa_smolvla.py:load_ckpt()` 内部**已经** `attach()` 对应 mode
（L0/L1/L2）再覆盖训练参数，**不要**在调用前再手动 `attach`，否则 `embed_suffix` 会被重复包装。
`eval/run_eval.py` 用 `--policy act/fa` 时必须同时给 `--ckpt`；FA 只支持 `--method skip`（Δ=0 即同步）。

观测：两路 RGB（agentview、腕部；基座渲染 360，ACT-L 渲染 256）与 8 维状态（末端位置 3、轴角 3、夹爪 2）。动作 7 维：
末端位置增量 3、姿态增量 3、夹爪 1（−1 张开，+1 闭合），相对控制，20 Hz。归一化系数取自各权重自带的预处理器统计。指令为任务级自然语言，SmolVLM2 分词（上限 48 token，改写模板见 `configs/instructions_{dev,test}.yaml`），ACT-L 用冻结 CLIP ViT-B/32 文本嵌入。
推理示例见 `eval/run_eval.py`（加载、前后处理、闭环）与 `policy_server/latency_bench.py`。

## 提交包解压后

`code/` 即仓库根，权重在同级 `weights/`。在 `code/` 下：`bash scripts/setup_env.sh`（装 `.env/`、下载底座与固定版本数据集）→
`bash scripts/verify_one_episode.sh`（找不到 `checkpoints/fa_L2_s1000/final.pt` 时自动用 `../weights/fa_L2_s1000.pt`；
也可 `FA_CKPT=../weights/fa_L2_s2000.pt bash scripts/verify_one_episode.sh`）。评测其他权重同理传
`--ckpt ../weights/<run>.pt`。训练阶段（act/fa/v2）首次会自动生成 `data/act_cache`（约 4.8 GB）。

## 一键运行（reproduce.sh）

```bash
bash scripts/reproduce.sh verify            # 1 组复核（调 verify_one_episode.sh：native/sync/fa 三局）
bash scripts/reproduce.sh e0                # 基座零样本
bash scripts/reproduce.sh act               # 训练 ACT-L（3 种子）
bash scripts/reproduce.sh fa                # 训练 v1 学习型权重 L0/L1/L2 × 3 种子（写 checkpoints/fa_*）
bash scripts/reproduce.sh v2                # v2 探索性复验：Stage D 11 个 run + Stage E 主比较/阶梯（写 checkpoints/D/、results_repro/E/）
bash scripts/reproduce.sh v2stats           # v2 主比较与 Holm 判定（eval/agg_E.py，α=0.025 主口径 + 0.05 披露 + 共用种子敏感性；有 actions 时另出 supp_E 平滑度）
bash scripts/reproduce.sh e3 e4 e5 stats    # 三条件、延迟扫描、消融、配对统计
bash scripts/reproduce.sh e6                # 延迟测量
bash scripts/reproduce.sh figures           # 图、视频、评测清单（读 results/）
DRY=1 bash scripts/reproduce.sh e3          # 只看命令
```

评测结果默认写 `results_repro/`，不覆盖提交的 `results/`。全部评测在单张 RTX 5080 上需数十小时（估算）。
打包：`bash scripts/pack.sh <学号> <姓名>` 产出 `_pack/<学号>-<姓名>-赛道A.zip`（code/ + weights/，含 9 份 FA
`train_log.csv` 与 `results/**/actions/*.npz`）；报告/图/视频由本地 `最终提交/pack.sh` 合入。

## 2cpu（原生 Linux + NVIDIA 驱动）用法

环境：`source scripts/env_2cpu.sh`（或直接用新 `scripts/env.sh` 的原生分支），再 `export HF_HUB_OFFLINE=1`；
它设 `PROJ=/root/projects/vla-hw3`、`HF_HOME=$PROJ/hf_cache`、`HF_ENDPOINT=https://hf-mirror.com`，并把 `$PROJ/.env/lib`
放在 `LD_LIBRARY_PATH` 最前（含 ffmpeg/torchcodec 共享库）。实测 `EGL_VENDOR=NVIDIA`，`GL_RENDERER` 为
`NVIDIA RTX PRO 5000 72GB Blackwell/PCIe/SSE2`，不是 llvmpipe。内容与新 `scripts/env.sh` 的原生分支重叠，保留作兼容
（`scripts/prun.sh` 仍 source 它）。

并行队列：`nohup bash scripts/prun.sh <并行数 4-8> > queue/logs/prun.log 2>&1 &`，任务放 `queue/pending/<名>.sh`
（文件里一行 `run_eval` 命令，工作目录为项目根），默认并发 6；任务名含 `E6` 的置独占标记、等其余任务排空后单独跑；
失败重试 3 次后再记 FAILED，完成/失败会 `mv` 到 `queue/{done,failed}/` 并写 `host.txt`。`queue/STOP` 停止领取新任务，
`queue/FINISH` 存在且 `pending` 清空后退出。

## 随机种子与协议

评测种子 1000/2000/3000 只决定流匹配噪声，初态号固定（test 0–9，主比较 0–19，dev 30–49）。训练种子与评测种子一一对应。
v1 协议见 `configs/eval_protocol.yaml`（tag `protocol-v1`）；v2 探索性复验见 `configs/eval_protocol_v2.yaml`（tag `protocol-v2`，5 种子 1000–5000，初态 0–29）。同一配置在不同机器上总体成功率一致，但约 12–14% 的单局结果会翻转。

## 许可证

| 组件 | 版本 | 许可证 |
|---|---|---|
| LeRobot | 0.7.1 | Apache-2.0 |
| lerobot/smolvla_libero | 1611e7b | Apache-2.0 |
| LIBERO（hf-libero） | 0.1.6 | MIT |
| lerobot/libero 数据集 | a1aaacb | Apache-2.0 |
| openai/clip-vit-base-patch32 | — | MIT（代码仓 openai/CLIP；HF 模型卡未声明许可证） |
