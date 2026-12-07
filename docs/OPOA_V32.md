# OPOA-VLA V3.2 F

F 从官方 `pi05_base` 开始，使用原版 LIBERO Spatial、Object、Goal、Long 的正式训练示范混训一个模型。训练更新完整 π0.5 主干、SigLIP、动作专家和投影，以及新增的 Pointmap 投影和 DRF 读出。两路原有相机同时用于训练和评测。

模型在最后一层联合注意力对动作 Query 到第三方匹配 Key 的分数做残差写回。FM 和 DRF 从同一次前向取得结果。部署保留当前观测的几何输入、QK 写回和原生去噪，DRF 只在训练中使用。

## 训练入口

两台服务器沿用 `uu` 环境及仓库锁定的模拟器版本。正式清单来自官方 `physical-intelligence/libero` 全量训练数据及原始两路相机的同步几何分片。`prepare_data.py` 的官方覆盖校验会检查训练轨迹、保留帧和原始示范对应关系。训前小样本清单可以用于形状和反向检查。

在 3090 服务器项目根目录，先按实际获准使用的设备设置 `CUDA_VISIBLE_DEVICES`。形状和常驻数组估算可在 CPU 上用四个虚拟设备运行。

```bash
export UU_BENCHMARK=libero
source scripts/env.sh
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 \
  python scripts/v32/train_full.py --project "$UU_ROOT" \
  --manifest data/opoa_v32/pilot_v1/manifest.json --mode plan
```

`plan` 不读取基座权重，也不创建检查点。显存估算只包含常驻参数、优化器状态、可选 EMA 和独立列出的梯度累积缓冲。反向计算的激活、临时通信空间和运行时开销需另测。`--mode backward-check` 会读权重并走一次完整反向，但不更新参数。

## 准备完整训练数据

对齐入口按照官方保留动作和任务名，为每条示范找到唯一的原始仿真轨迹。准备流程优先复用本地官方 LeRobot 文件，通过字节范围下载其余动作和仿真状态，缓存放在 `data/opoa_v32/sources`。随后从原版场景的两路相机构建 RGB-D 分片，训练尺度由全部正式训练帧计算。正式分片支持内存映射和随机读单行，现有小样本 NPZ 分片也可读取。

```bash
bash scripts/v32/prepare_official.sh sources
CUDA_VISIBLE_DEVICES=3 MUJOCO_EGL_DEVICE_ID=3 bash scripts/v32/prepare_official.sh render
```

渲染入口需先安装锁定版本的 `code/LIBERO`，并在 `configs/libero_original` 配置原版数据路径。阶段可分开执行，`all` 依次执行两阶段。中断后重跑相同命令会复用下载结果，渲染从最后完成的示范继续。

## 正式训练

3090 的 `uu` 环境可通过 `python -m pip install -r configs/requirements-swanlab.txt` 安装训练日志依赖。SwanLab 使用 `SWANLAB_API_KEY` 或本机文件 `configs/local/swanlab_api_key`，本机密钥文件的权限为 0600。

正式数据和训练资源就绪后，在项目目录运行以下入口。设置 `CUDA_VISIBLE_DEVICES` 为已分配的四张卡。

```bash
python scripts/v32/train_full.py --project "$UU_ROOT" \
  --manifest data/opoa_v32/official_mix/manifest.json \
  --mode train --output checkpoints/opoa_v32_f_full \
  --fsdp-devices 4 --micro-batch-size 4 --accumulation-steps 64 \
  --swanlab-project OPOA-VLA
```

示例使用四卡，每卡每次前向一个样本。两参数相乘得有效 batch 256。FSDP 默认使用当前可见设备。默认计划为 30,000 次更新，预热 10,000 次，学习率涨到 `5e-5` 后维持该值，EMA 为 `0.999`。`--ema-decay 0` 节省一份模型参数显存，采用它时应记录与官方配方的差异。

每次更新前，训练入口先累计整个有效 batch 的有效 DRF 标量数，再按该分母累计各微批次梯度。空标签分组不参与平均，FM 和 DRF 对全量可训练权重的梯度都进入同一次 AdamW 更新。

训练使用光度增强，使 RGB 像素块和 Pointmap 保持同一网格。

重启时使用同一个输出目录和训练设置，加上 `--resume`。程序恢复最近一次完整保存的步数、模型、AdamW 和 EMA，按原来的随机种子和数据顺序从下一步继续。收到 SIGINT 或 SIGTERM 后，程序在微批次之间检查停止请求，保存最后一次完成的更新。

默认在第一步、最后一步以及每 100 次更新或距上次保存满 60 分钟时保存。保存发生在完整更新结束后，可用 `--save-every`、`--save-every-minutes` 调整。新 checkpoint 提交成功后自动清理旧 checkpoint。默认 `--keep-period 0` 保留最新一份，保存期间需要同时容纳两份。可提高 `--keep-period` 以额外保留指定步数倍数的 checkpoint。

配置 `--swanlab-project` 后，每次完成更新会向 SwanLab 记录 FM、DRF、总损失、梯度范数、匹配数、学习率和吞吐。实验 ID 保存在输出目录的 `swanlab.json`，在同一目录续训会接回同一个云端实验。本地 SwanLab 日志保存在输出目录的 `swanlab/`。可以用 `--swanlab-run-id` 接到已创建的云端实验，并用 `--swanlab-require-cloud` 要求连接成功后才进入参数更新。

## 产物

- `run.json` 保存数据清单摘要、训练尺度、归一化文件摘要及超参数。
- 每个完整 checkpoint 的 `params/` 用 OpenPI 的格式保存可推理权重，`train_state/` 保存继续训练所需的状态，`assets/` 保存归一化统计。
- 迁移推理时，携带对应的 `run.json`、检查点的 `params/` 和 `assets/`。代码通过项目私有 GitHub 仓库同步，权重和数据放在各服务器的项目目录下。

## 双卡 LoRA

同一训练入口加 `--fine-tune lora`，训练仍从 `pi05_base` 开始。视觉语言 Gemma 使用 rank 16，动作专家使用 rank 32，两者均在注意力和前馈层启用 LoRA。动作输入输出、时间投影和 F 的新增模块也参与训练。每卡复制冻结的 BF16 主干时使用 `--fsdp-devices 1`，两卡分摊微批样本。可用 `--mode backward-check --probe-repeats 3` 实测显存和预热后吞吐，微批大小和累积步数相乘得到有效 batch。

正式训练沿用 `pi05_libero` 的 200 个语言位置。反向验收可以加 `--prompt-slots 24` 试测去掉尾部空位的吞吐。正式训练集的 40 条任务指令最多需要 21 个 token，数据入口会逐条验证有效 token 的完整性。

LoRA 断点只存可训练参数、AdamW、EMA 和归一化统计。续训及推理时还需要同一份 `models/pi05_base/params`，加载时会核对基座摘要。配合 `--steps 30000 --save-every 30000 --save-every-minutes 720 --keep-period 0`，训练每满十二小时在一次完整更新结束后滚动保存，正常结束或收到停止信号时也会保存。

## 4090 评测

传入某个已完成的 checkpoint 步数目录，另选一个可写的结果目录。默认不保存视频。Camera 单项可用 `--category camera`，单回合验收可加 `--max-cases 1`。与已有完整 Plus 的官方结果对照时，使用 `--category all` 跑相同列表，并从生成的汇总里读取 Camera 指标。

```bash
bash scripts/eval_libero_benchmark.sh --policy F --checkpoint "$F_CHECKPOINT" \
  --out results/opoa_v32_f_libero

bash scripts/eval_libero_plus_benchmark.sh --policy F --checkpoint "$F_CHECKPOINT" \
  --category all --out results/opoa_v32_f_libero_plus
```
