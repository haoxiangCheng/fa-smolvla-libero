# FA-SmolVLA

在 LIBERO 上比较推理延迟对机器人操作成功率的影响。基于 LeRobot 的 SmolVLA 和 ACT，加入异步执行、在途动作条件化和前瞻状态预测。

推理耗时 Δ 个控制步时，Skip 从新动作块的第 Δ 个位置开始执行（下标从 0 起）。L0 继续训练原模型，L1 将等待期间的动作作为固定前缀，L2 在 L1 上预测切换时刻的状态。

## 运行

在 Linux 或 WSL2 上准备 NVIDIA GPU、micromamba 和 uv。从仓库根目录执行以下命令。安装脚本创建 `.env/`，下载模型、训练数据和 LIBERO 场景。

```bash
bash scripts/setup_env.sh
mkdir -p checkpoints/fa_L2_s1000
curl -fL https://github.com/haoxiangCheng/fa-smolvla-libero/releases/download/v1.0-weights/fa_L2_s1000.pt \
  -o checkpoints/fa_L2_s1000/final.pt
bash scripts/verify_one_episode.sh
```

验证脚本分别运行原生策略、同步策略和 L2（Δ = 4），结果写入 `results/verify/`。已有权重可用 `FA_CKPT` 指定路径。

[下载 v1 权重、动作轨迹和校验文件](https://github.com/haoxiangCheng/fa-smolvla-libero/releases/tag/v1.0-weights)。批量评测从 `checkpoints/<模型名>/final.pt` 读取权重，例如 `checkpoints/act_lang_s2000/final.pt`。

## 复现实验

```bash
bash scripts/reproduce.sh e0                  # 零样本基线
bash scripts/reproduce.sh act fa              # 训练 ACT-L 和 L0、L1、L2
bash scripts/reproduce.sh e3 e4 e5 stats      # 指令与环境扰动、延迟扫描、消融、配对统计
bash scripts/reproduce.sh e6                  # 单环境推理延迟
bash scripts/reproduce.sh v2 v2stats          # v2 训练、评测与 Holm 校正
```

评测结果默认写入 `results_repro/`。用 `DRY=1 bash scripts/reproduce.sh e3` 查看命令。仓库的 `results/` 只收录部分实验记录。

| 协议 | 种子 | 测试初态 |
|---|---|---|
| [v1](configs/eval_protocol.yaml) | 1000、2000、3000 | 0–9，主比较 0–19 |
| [v2 探索性复验](configs/eval_protocol_v2.yaml) | 1000 到 5000，间隔 1000 | 0–29 |

训练代码见 [train/](train/)，异步执行与评测见 [eval/](eval/)，延迟测量见 [policy_server/](policy_server/)。

## 第三方组件

| 组件 | 版本 | 许可证 |
|---|---|---|
| LeRobot | 0.7.1 | Apache-2.0 |
| lerobot/smolvla_libero | 1611e7b | Apache-2.0 |
| LIBERO（hf-libero） | 0.1.6 | MIT |
| lerobot/libero 数据集 | a1aaacb | Apache-2.0 |
| openai/clip-vit-base-patch32 | — | MIT（代码仓 openai/CLIP；HF 模型卡未声明许可证） |
