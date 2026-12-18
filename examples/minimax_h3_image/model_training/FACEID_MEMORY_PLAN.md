# 原分辨率 FaceID 显存优化方案

## 已实现：原分辨率 + 解码 checkpoint

移除 latent 插值及相应的对齐矩阵缩放。原分辨率、VAE tiling 及图像坐标保持一致；tile batch 固定为 1。FaceID 默认开启 `--faceid_decode_checkpoint`，通过 `--no-faceid_decode_checkpoint` 可关闭对照。

采用 PyTorch `checkpoint(..., use_reentrant=False)`：tile checkpoint 减少跨 tile 累积的激活，block checkpoint 降低单个 tile 反向重算的激活峰值。冻结 VAE 参数但保留输入梯度；不采用 no_grad/detach。权重常驻开销不变，单层工作区与最终图像仍需显存。增加重算时间，不能保证 80GB 卡一定不 OOM。

阶段二沿用 QUICKSTART 命令，删除旧 `--faceid_decode_max_size`，加入：

```bash
--use_gradient_checkpointing \
--faceid_decode_checkpoint \
--faceid_sigma_min 0.1 --faceid_sigma_max 0.55
```

不需要重建 version=2 缓存。普通推理和其他训练入口默认不启用新增 checkpoint。

## DiT 反向重算 OOM：激活 CPU offload

若报错位于 `minimax_h3_dit.py` 的 MLP/LoRA 重算，阶段二可同时传入：

```bash
--use_gradient_checkpointing \
--use_gradient_checkpointing_offload \
--faceid_decode_checkpoint
```

FaceID 入口现在以当前训练参数覆盖缓存中的两个 DiT checkpoint 开关；无需重建 version=2 缓存。此选项将 DiT checkpoint 保存的张量移到 CPU，不卸载 VAE 权重，不改变训练分辨率或 LoRA 目标层。会增加主机 RAM 和传输开销；单层重算仍需 GPU 显存，尚未验证真实大模型峰值。

DDP 每卡保留模型副本，不合并显存；当前 microbatch=1，增加梯度累积不能降低单样本激活峰值。缓存已固定图像规格，阶段二修改 `--max_pixels` 不会缩小缓存 latent。

## 后续方案：ZeRO-3 + 独立教师 + 解码 checkpoint

可行，但当前 FaceID 入口尚未支持；不能直接使用 full/accelerate_config_zero3.yaml 声称可以训练。

ZeRO-3 能分片 DiT 参数以及训练参数梯度/优化器状态。LoRA 的优化器状态较小，因此主要收益来自冻结 DiT 的参数分片；它不解决 VAE 激活显存，仍需解码 checkpoint。

实施要求：

1. 在 accelerator.prepare 后、禁用 ZeRO-3 初始化上下文中加载每卡独立的冻结 VAE 解码器和 FP32 ArcFace。用普通容器持有，排除出 engine/optimizer/LoRA checkpoint。训练时不用编码器，以进一步减少常驻显存。
2. engine 管理 DiT 和实际参与迭代的模型。不能让本地教师引用 engine 内已分片的 VAE 权重。
3. 保持 rank-local sigma 门控；VAE/ArcFace 不产生 collective。若让 VAE 分片，必须另行处理各 rank 分支一致性和 checkpoint 重算通信顺序，否则有挂起风险。
4. 不混用项目磁盘 offload 或通用 model CPU offload。若仍需降低参数显存，使用 DeepSpeed 自身参数 CPU offload；PCIe 通信和 CPU RAM 成本需单独评估。
5. 先做两卡、混合有效/无效 sigma 的多步前后向，确认参数更新、无通信挂起、保存重载；再测八卡真实输入峰值及吞吐。

## 验证与限制

已运行 `tests/faceid/test_decode_checkpoint.py`：缩小的真实解码器结构、生产 tiling/stitching 路径，checkpoint 开关输出和 latent 梯度一致，冻结权重没有梯度。六档 sigma 门控测试也通过。

尚未进行实际大模型原分辨率完整训练峰值验证，也尚未实现/验证 FaceID 专用 ZeRO-3 入口。进一步优化应优先考虑教师激活 CPU offload（不是权重清空到磁盘），但必须测量主机内存与数据搬运开销。
