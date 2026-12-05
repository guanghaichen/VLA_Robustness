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

把官方 LeRobot 数据放在 `data/lerobot/physical-intelligence/libero`，对应的原始 40 份 HDF5 示范放在 `data/libero_original_raw` 下的 `libero_spatial`、`libero_object`、`libero_goal`、`libero_10` 四个目录，每个文件以 `_demo.hdf5` 结尾。对齐入口按照官方保留动作和任务名为每条示范找到唯一的原始仿真轨迹。随后用同一时刻的原版相机 RGB-D 生成分片，训练尺度用全部正式训练帧计算。正式分片支持内存映射和随机读单行，现有小样本 NPZ 分片也可读取。

```bash
python -m v32.align_official_replays \
  --official-root data/lerobot/physical-intelligence/libero \
  --raw-root data/libero_original_raw --out data/opoa_v32/official_replays

python -m v32.prepare_data build --project . \
  --sources data/opoa_v32/official_replays/sources.json \
  --official-root data/lerobot/physical-intelligence/libero \
  --out data/opoa_v32/official_mix --egl-device "$MUJOCO_EGL_DEVICE_ID"
```

## 正式训练

正式数据和训练资源就绪后，可以通过以下入口训练。

```bash
python scripts/v32/train_full.py --project "$UU_ROOT" \
  --manifest data/opoa_v32/official_mix/manifest.json \
  --mode train --output checkpoints/opoa_v32_f_full \
  --fsdp-devices 4 --micro-batch-size 4 --accumulation-steps 64
```

示例使用四卡，每卡每次前向一个样本。两参数相乘得有效 batch 256。FSDP 默认使用当前可见设备。默认计划为 30,000 次更新，预热 10,000 次，学习率涨到 `5e-5` 后维持该值，EMA 为 `0.999`。`--ema-decay 0` 节省一份模型参数显存，采用它时应记录与官方配方的差异。

每次更新前，训练入口先累计整个有效 batch 的有效 DRF 标量数，再按该分母累计各微批次梯度。空标签分组不参与平均，FM 和 DRF 对全量可训练权重的梯度都进入同一次 AdamW 更新。重启使用相同参数和 `--resume`，从最近一个完整 checkpoint 继续。

训练使用光度增强，使 RGB 像素块和 Pointmap 保持同一网格。

## 产物

- `run.json` 保存数据清单摘要、训练尺度、归一化文件摘要及超参数。
- 每个完整 checkpoint 的 `params/` 用 OpenPI 的格式保存可推理权重，`train_state/` 保存继续训练所需的状态，`assets/` 保存归一化统计。
- 迁移推理时，携带对应的 `run.json`、检查点的 `params/` 和 `assets/`。代码通过项目私有 GitHub 仓库同步，权重和数据放在各服务器的项目目录下。

## 4090 评测

传入某个已完成的 checkpoint 步数目录，另选一个可写的结果目录。默认不保存视频。Camera 单项可用 `--category camera`。与已有完整 Plus 的官方结果对照时，使用 `--category all` 跑相同列表，并从生成的汇总里读取 Camera 指标。

```bash
bash scripts/eval_libero_benchmark.sh --policy F --checkpoint "$F_CHECKPOINT" \
  --out results/opoa_v32_f_libero

bash scripts/eval_libero_plus_benchmark.sh --policy F --checkpoint "$F_CHECKPOINT" \
  --category all --out results/opoa_v32_f_libero_plus
```
