# OPOA-VLA V4.0 G

G 从 `pi05_base` 初始化，将正式 LIBERO 原始双相机的 Pointmap 交给 8 个场景查询和末层动作专家的逐点几何 Key。每层观察 token 读原生前缀，场景查询读观察和自身，动作专家读全部有效前缀。场景查询在非末层用原生视觉注意力聚合基座 XYZ，层间几何投影及末层 Key 投影采用零初始化。

语言仍使用锁定的 π0.5 LIBERO 配置和 200 位补齐。训练更新 SigLIP 与视觉投影、原动作专家与动作及时间映射、场景查询、几何投影和 DRF 读出。冻结 Gemma 的原生参数，梯度可穿过其计算传回可训练输入。

原生 FM 和 DRF 使用同一次联合前向。最后一层仅在动作读取的视觉 Key 注入 XYZ，随后按物理匹配和原生 Value 门控写回第三方 logits。部署在带有 SQ 的前缀缓存中保存末层 AE 专用几何 Key，去噪复用该缓存和当前观测的门控。部署只加载用于生成动作的权重。

## 双卡验收与训练

使用原有 `uu` 环境，设置已获准的两个 GPU。显存和参数统计可通过 `--mode plan` 检查。`--mode backward-check --probe-objective drf` 测试 DRF 到可训练模块的梯度。`--mode update-check` 使用正式数据走一次含 AdamW 与 EMA 的完整更新，结果保存在进程内存。

```bash
export UU_BENCHMARK=libero
source scripts/env.sh
JAX_PLATFORMS=cuda python -u scripts/v32/train_full.py \
  --project "$UU_ROOT" --manifest data/opoa_v32/official_mix/manifest.json \
  --group G --mode train --output checkpoints/opoa_v4_g \
  --fsdp-devices 2 --micro-batch-size 4 --accumulation-steps 64 \
  --save-every 30000 --save-every-minutes 720 --keep-period 0 \
  --swanlab-project OPOA-VLA --swanlab-require-cloud
```

同一运行目录可加 `--resume` 恢复 AdamW、EMA 和参数。检查点保存可训练树，启动或推理时用训练记录中的摘要校验 `models/pi05_base/params`，再加载冻结部分。

## 4090 评测

把 G 检查点的 `params/`、`assets/` 和同级训练目录中的 `run.json` 按原目录层级复制到评测机。4090 需要同一份 `models/pi05_base/params`。

```bash
bash scripts/eval_libero_benchmark.sh --policy G --checkpoint "$G_CHECKPOINT" \
  --out results/opoa_v4_g_libero
bash scripts/eval_libero_plus_benchmark.sh --policy G --checkpoint "$G_CHECKPOINT" \
  --category camera --out results/opoa_v4_g_plus_camera
```

## A100 CUDA 11 入口

A100 使用同一数据、基座及训练目标的 PyTorch 实现。CUDA 11 环境的 FSDP 只分片可训练参数。冻结的 Gemma 以常量缓冲区放在每张卡上，其矩阵投影使用 BF16，嵌入和归一化保留原精度。使用 `scripts/v32/a100/submit_donau.sh g-probe` 验收双卡，正式训练入口为 `g-train`。A100 的原生分片断点供同一训练配置续训。
