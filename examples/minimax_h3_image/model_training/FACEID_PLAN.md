# MiniMax-H3-Image 参考图生图 LoRA 的 FaceID 约束方案

## 目标与输入输出

训练样本包含目标图 `image`、文本 `prompt` 和身份参考图 `edit_image`（可通过 `--faceid_reference_key` 改名）。DiT 仍按原有 flow matching SFT 训练目标图；FaceID 只约束参考图中的身份被目标输出保留。参考图不作为目标图的替代品，也不把目标图的 ArcFace 特征当作监督标签。

## 实现

`train_faceid.py` 分为两个阶段：

1. `sft:data_process` 用 SCRFD 检测参考图的唯一人脸，按 ArcFace 五点模板缓存对齐矩阵和 512 维参考 embedding；embedding、检测器和 ArcFace 权重均带版本/哈希校验并写入 `.pth` 缓存。
2. `sft:train` 从 flow matching 的带噪 latent 和预测速度计算可微的 `x0` 估计，经过 MiniMax VAE 解码、缓存的对齐矩阵和冻结 ArcFace，计算 `L_faceid = 1 - cos(e_pred, e_ref)`，总损失为 `L_fm + faceid_weight * L_faceid`。

ArcFace 教师不注册为训练模块，因此不会进入 LoRA、优化器或 checkpoint。FaceID 关闭（权重为 0）时退化为原 SFT；检测不到唯一人脸的样本只记录 `reference_valid=false` 并跳过约束。对齐矩阵假定参考图与目标图尺寸/构图一致，这是参考图生图数据应满足的契约；若目标图发生大幅裁剪，应先统一预处理。

## 建议验证

先用 1 个样本完成缓存和 1 个训练 step，检查 `loss/faceid`、`faceid/cosine` 是否为有限值且 LoRA 参数有梯度；再做关闭 FaceID（`--faceid_weight 0`）与开启 FaceID 的固定 seed 对照。正式结果至少报告身份相似度、编辑/生成质量和失败样本数，不能只依据训练 loss 判断身份保持。

## 显存注意事项

已停用 latent 缩放：隔离实验发现缩至 512px 后 cosine 仅 0.131，原分辨率约 0.558。
FaceID 固定使用原分辨率，解码 tile batch=1，并默认开启 tile 和 block 两级非重入 checkpoint。
详情参见 [显存优化方案](FACEID_MEMORY_PLAN.md)。

## 训练指标排查

FaceID 的输入范围必须与缓存测试一致：ArcFace 输入为对齐后的 RGB `[-1, 1]`。训练分支先把 VAE 的 ImageNet 归一化输出还原到 `[0, 1]`，再转换到 `[-1, 1]`。若遗漏第二步，`faceid/cosine` 会接近 0，而 `loss/faceid` 仍满足 `loss/faceid = 1 - faceid/cosine`，这会表现为两条曲线背离但实际是输入域错误。

## Sigma 门控

FaceID 默认仅在 sigma ∈ [0.1, 0.55] 启用，六步中覆盖 0.5328 和 0.2320。其余时刻继续 FM 训练但跳过可微 VAE/ArcFace 计算。原采样分布不变；因此同样权重下 FaceID 的平均贡献会降低，暂不自动增大权重补偿。相似度仅对有效样本聚合，并按 sigma 分开记录。测试 `PYTHONPATH=. python tests/faceid/test_sigma_gate.py` 覆盖六档门控、跳过解码、损失关系和有限梯度；这是轻量替身测试，不代表实际大模型训练或质量验证。
