# OPOA-VLA V3.2 F 在 A100 上的训练

项目位于 `/home/dallgdaxrjxylhlsktzu/dlcs-share33/cgh`。项目源码放在 `src/VLA_Robustness`，OpenPI 固定为 `215abfb217dbac7d5f1273282331b9b1866c0479`。训练环境位于 `envs/uu`。正式训练分片、π0.5 基座、运行日志和模型分别放在 `data`、`models`、`logs` 和 `checkpoints`。

A100 的 ARM64 环境使用 Python 3.10、PyTorch 2.0.1、CUDA 11.7 和 NCCL 2.14.3。JAX 0.5.3 在 CPU 上复用 OpenPI 的数据整理、采样、光度增强和权重读取。SigLIP 的第一层把原有无重叠卷积写成同权重的 FP32 图像块投影。训练采用 BF16 前向、FP32 主权重、FP32 梯度通信与累积、AdamW 以及放在内存中的 FP32 EMA。

双卡把 4 个样本分成每卡 2 个，累积 64 次得到有效 batch 256。训练使用原有 LIBERO 正式混训划分、相同的训练样本顺序和随机输入、相同 F 前向和损失。完整配方为 30,000 次更新、10,000 次预热、学习率升至 `5e-5`、EMA 设为 `0.999`。

## 运行

登录节点用下面的入口提交 Donau 作业。第二条命令在正式分片和权重通过完整性检查后可提交正式训练。第三条命令恢复同一训练的更新步、AdamW 和 EMA。

```bash
cd /home/dallgdaxrjxylhlsktzu/dlcs-share33/cgh
bash src/VLA_Robustness/scripts/v32/a100/submit_donau.sh probe
bash src/VLA_Robustness/scripts/v32/a100/submit_donau.sh train
bash src/VLA_Robustness/scripts/v32/a100/submit_donau.sh train --resume
```

短验收使用 32 帧试用清单，执行两次短更新并输出显存峰值。正式训练滚动保留最近一份检查点。断点续训使用相同的双卡分片和训练设置。

如配置 SwanLab，使用跟踪参数 `--swanlab-project OPOA-VLA --swanlab-require-cloud`，并通过本机私有配置 `configs/local/swanlab_api_key` 或作业环境中的 `SWANLAB_API_KEY` 提供凭据。

## 验证记录

- `configs/core_ready.json` 记录实际训练环境及试用样本的图像、动作和 DRF 输入验收。
- `logs/cuda11_fsdp_patch.log` 记录双卡 BF16、NCCL、AdamW 和图像块投影验收。
- `logs/f_memory_probe_b4.log` 记录完整 F 模型尺寸的双卡显存验收。每个探测更新使用两个微批。第二次更新已经持有 AdamW 状态，可以检查带优化器状态的反向显存。
- `models/pi05_base/.transfer_verified` 记录基座、归一化和分词器与 3090 来源文件的 SHA-256 一致性。
- `data/opoa_v32/official_mix/a100_verified.json` 记录正式清单和分片校验结果。
