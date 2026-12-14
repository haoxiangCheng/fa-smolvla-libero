# FA-SmolVLA：推理延迟下的在途动作条件化（课程作业，赛道 A）

> 草案。标【待补】处等学习型方法（L0/L1/L2，分支 `s3-2cpu`）并入后填写。

## 复现部分与自主部分

| 类别 | 内容 |
|---|---|
| 复现 | LeRobot 0.7.1、SmolVLA（`lerobot/smolvla_libero@1611e7b`，Apache-2.0）、LIBERO、ACT 原实现 |
| 自主 | 异步执行器与评测协议、PARA/PERT 扰动、运动学状态外推、L1/L2【待补】、ACT 语言条件化、延迟测量、配对统计与出图 |

## 目录

```
configs/        评测协议、改写指令模板、外推增益
train/          ACT-L 数据缓存与训练；学习型方法【待补】
eval/           评测入口、异步执行器、扰动、统计、出图、评测清单
policy_server/  单环境闭环推理与延迟测量
scripts/        环境安装、复现入口、队列与监控
results/        逐局记录（episodes.csv）与配对统计
checkpoints/    权重
```

## 环境

实测环境：Ubuntu（WSL2）、RTX 5080 16 GB、Python 3.12、PyTorch 2.11.0+cu128。需先装 `micromamba` 与 `uv`，无需 sudo。

```bash
PROJ=$PWD bash scripts/setup_env.sh      # 建 .env/、装依赖、下载权重与数据集；精确版本见 requirements.lock.txt
```

`scripts/env.sh` 里有两处机器相关设置，运行前核对：

- `PROJ` 写死为 `$HOME/projects/vla-hw3`，放在别处须改。
- `GALLIUM_DRIVER=d3d12` 等只用于 WSL2；原生 Linux + NVIDIA 驱动删掉这几个变量。

## 一键运行

```bash
bash scripts/reproduce.sh verify            # 1 局复核：加载基座跑 1 个 episode，输出 csv 末行与视频
bash scripts/reproduce.sh e0                # 基座零样本
bash scripts/reproduce.sh act               # 训练 ACT-L（3 种子）
bash scripts/reproduce.sh e3 e4 e5 stats    # 三条件、延迟扫描、消融、配对统计
bash scripts/reproduce.sh e6                # 延迟测量
bash scripts/reproduce.sh figures           # 图、视频、评测清单（读 results/）
DRY=1 bash scripts/reproduce.sh e3          # 只看命令
```

评测结果默认写 `results_repro/`，不覆盖提交的 `results/`。全部评测在单张 RTX 5080 上需数十小时（估算）。

## 随机种子与协议

评测种子 1000/2000/3000 只决定流匹配噪声，初态号固定（test 0–9，主比较 0–19，dev 30–49）。训练种子与评测种子一一对应。协议见 `configs/eval_protocol.yaml`，git tag `protocol-v1`。同一配置在不同机器上总体成功率一致，但约 12–14% 的单局结果会翻转。

## 权重与推理示例

| 权重 | 说明 |
|---|---|
| `checkpoints/act_lang_s{1000,2000,3000}/final.pt` | ACT-L，50k 步，每个约 199 MB |
| 【待补】L2 权重 | 动作专家 + Δ 嵌入 + 前瞻状态头 |
| 基座 | 不随包提交，从 Hugging Face 下载 |

观测：两路 RGB（agentview、腕部；基座渲染 360，ACT-L 渲染 256）与 8 维状态（末端位置 3、轴角 3、夹爪 2）。动作 7 维：末端位置增量 3、姿态增量 3、夹爪 1（−1 张开，+1 闭合），相对控制，20 Hz。归一化系数取自各权重自带的预处理器统计。

推理示例见 `eval/run_eval.py`（加载、前后处理、闭环）与 `policy_server/latency_bench.py`。

## 许可证

| 组件 | 版本 | 许可证 |
|---|---|---|
| LeRobot | 0.7.1 | Apache-2.0 |
| lerobot/smolvla_libero | 1611e7b | Apache-2.0 |
| LIBERO（hf-libero） | 0.1.6 | MIT |
| lerobot/libero 数据集 | a1aaacb | 【待核实】 |
| openai/clip-vit-base-patch32 | — | 【待核实】 |
