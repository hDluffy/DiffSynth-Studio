# MiniMax-H3-Image FaceID LoRA 操作流程

下面命令假定在 DiffSynth-Studio 根目录执行，数据 metadata 为 CSV，至少包含三列：

- `image`：目标输出图
- `prompt`：目标图文本描述
- `edit_image`：身份参考图

参考图和目标图应保持相同主体，建议主体尺寸和构图差异不要过大。

## 1. 准备依赖和权重

准备以下本地文件：

```text
models/arcface/backbone.pth       # ArcFace iResNet100 backbone
models/scrfd/det_10g.onnx         # SCRFD 人脸检测模型
```

检查训练脚本和依赖：

```bash
python -m py_compile \
  examples/minimax_h3_image/model_training/train_faceid.py \
  diffsynth/extensions/faceid/*.py
python -c "import insightface, torch; print('insightface/torch ready')"
```

## 2. 阶段一：生成 FaceID 缓存

此阶段读取原始数据，缓存目标图 latent、文本条件以及参考图的 ArcFace embedding 和对齐矩阵。检测器只在此阶段使用。

```bash
mkdir -p models/train

accelerate launch examples/minimax_h3_image/model_training/train_faceid.py \
  --dataset_base_path data/mv-pairs-h3 \
  --dataset_metadata_path data/mv-pairs-h3/metadata.csv \
  --data_file_keys image,edit_image \
  --extra_inputs edit_image \
  --max_pixels 16777216 \
  --min_pixels 4194304 \
  --dataset_repeat 1 \
  --model_id_with_origin_paths "MiniMax/MiniMax-H3:FL2VA/text_encoder/model*.safetensors,MiniMax/MiniMax-H3-Image:transformer/model*.safetensors,MiniMax/MiniMax-H3-Image:pdd_fused_heads.safetensors,MiniMax/MiniMax-H3-Image:vae/diffusion_pytorch_model.safetensors" \
  --learning_rate 1e-4 \
  --num_epochs 1 \
  --remove_prefix_in_ckpt pipe.dit. \
  --output_path models/train/h3-faceid-cache-v2 \
  --lora_base_model dit \
  --lora_target_modules "attn.qkv_proj,attn.out_proj,mlp.fc1,mlp.fc2" \
  --lora_rank 32 \
  --use_gradient_checkpointing \
  --task sft:data_process \
  --faceid_weights models/arcface/backbone.pth \
  --faceid_detector_path models/scrfd/det_10g.onnx \
  --faceid_reference_key edit_image \
  --offload_models "MiniMax/MiniMax-H3-Image:transformer/model*.safetensors,MiniMax/MiniMax-H3-Image:pdd_fused_heads.safetensors"
```

缓存完成后应看到类似目录：

```text
models/train/h3-faceid-cache/0/*.pth
```

若某个样本没有检测到唯一人脸，该样本仍会缓存，但会标记 `reference_valid=false`，训练时跳过 FaceID 项。

## 3. 阶段二：训练 FaceID LoRA

此阶段不再读取 metadata，也不需要 SCRFD 检测器；它直接读取阶段一生成的 `.pth` 缓存。

```bash
accelerate launch examples/minimax_h3_image/model_training/train_faceid.py \
  --dataset_base_path models/train/h3-faceid-cache-v2 \
  --data_file_keys image \
  --dataset_repeat 1 \
  --model_id_with_origin_paths "MiniMax/MiniMax-H3:FL2VA/text_encoder/model*.safetensors,MiniMax/MiniMax-H3-Image:transformer/model*.safetensors,MiniMax/MiniMax-H3-Image:pdd_fused_heads.safetensors,MiniMax/MiniMax-H3-Image:vae/diffusion_pytorch_model.safetensors" \
  --learning_rate 1e-4 \
  --num_epochs 120 \
  --remove_prefix_in_ckpt pipe.dit. \
  --output_path models/train/h3-faceid-lora-v2 \
  --lora_base_model dit \
  --lora_target_modules "attn.qkv_proj,attn.out_proj,mlp.fc1,mlp.fc2" \
  --lora_rank 32 \
  --use_gradient_checkpointing \
  --use_gradient_checkpointing_offload \
  --task sft:train \
  --faceid_weights models/arcface/backbone.pth \
  --faceid_weight 0.1 \
  --faceid_sigma_min 0.1 --faceid_sigma_max 0.55 \
  --faceid_decode_checkpoint \
  --enable_tensorboard_log \
  --offload_models "MiniMax/MiniMax-H3:FL2VA/text_encoder/model*.safetensors"
```

建议先用 `--dataset_repeat 1 --num_epochs 1 --faceid_weight 0.02` 做单轮 smoke test，确认训练能反向传播后，再增加重复次数和权重。 FaceID 保留原分辨率，默认启用 tile/block 解码 checkpoint；旧的 --faceid_decode_max_size 参数已禁用。
  --faceid_decode_checkpoint`，该参数只影响身份损失分支，不改变目标图训练分辨率。

## 4. 检查结果

训练结束后，LoRA 文件位于：

```text
models/train/h3-faceid-lora/
```

先用原有 MiniMax-H3-Image LoRA 验证脚本加载该目录中的 checkpoint，再固定相同输入比较：

- `--faceid_weight 0` 的基线
- `--faceid_weight 0.02` 或 `0.05` 的 FaceID 版本

同时检查身份相似度、图像质量和失败样本，不要只根据训练 loss 判断效果。


## 5. 查看 TensorBoard

训练阶段加入 `--enable_tensorboard_log` 后，日志写入训练输出目录。另开终端执行：

```bash
tensorboard --logdir models/train/h3-faceid-lora --port 6006 --bind_all
```

浏览器访问 `http://<训练服务器IP>:6006`，重点查看 `loss/fm`、`loss/faceid`、`loss/faceid_weighted` 和 `faceid/cosine`。

如果使用过旧版本缓存，必须重新执行阶段一。新版缓存会分别保存参考图的身份 embedding 和目标图的人脸对齐矩阵；旧缓存使用参考图矩阵裁剪目标图，在构图变化明显时会导致 `faceid/cosine` 接近 0。

### FaceID sigma 门控

默认 `--faceid_sigma_min 0.1 --faceid_sigma_max 0.55`（包含边界）。六步 schedule 中仅 0.5328、0.2320 启用身份损失；FM 仍使用原始六步均匀采样，不进行区间重采样。无需重建 version=2 缓存，重启训练生效，建议使用新的输出目录。

TensorBoard 的 `faceid/cosine` 和 `loss/faceid` 仅记录有效样本，未启用时不填零；`loss/faceid_weighted` 未启用时为零，反映对总损失的实际贡献。多卡指标聚合所有 rank；`faceid/valid_samples` 为当前 microstep 全局有效样本数，`faceid/active` 为启用比例。`faceid/cosine_sigma_0.5328` 和 `faceid/cosine_sigma_0.2320` 分别统计两档相似度。横轴保持训练 microstep，稀疏曲线的空缺表示该步没有有效样本，不是相似度为零。

## 6. 固定四个训练样本比较各 epoch

使用原始 CSV（`image,prompt,edit_image`），不是阶段一的 `.pth` 缓存。单进程运行：

```bash
CUDA_VISIBLE_DEVICES=0 python examples/minimax_h3_image/model_training/validate_faceid_epochs.py \
  --lora_dir models/train/h3-faceid-lora \
  --dataset_base_path data/mv-pairs \
  --dataset_metadata_path data/mv-pairs/metadata.csv \
  --output models/train/h3-faceid-epoch-validation \
  --sample_seed 42 --seed 42
```

可先追加 `--prepare_only`，不加载模型，只生成并核对 `samples.json`。去掉该参数即可使用同一输出目录运行。脚本按数字顺序遍历 `epoch-N.safetensors`；横轴保留文件编号（训练 logger 从 epoch-0 开始），每个 epoch 清空上一份热加载 LoRA，不向底模累积融合。默认 BF16，Text Encoder CPU offload，ArcFace CPU 评分，不新增量化。依赖现有 FaceID 环境及 `matplotlib`。

默认按训练入口的图像处理方式使用 `--min_pixels 4194304 --max_pixels 16777216`；若训练规格不同，显式设置对应参数。可指定 `--height` 和 `--width` 固定验证尺寸。所有 epoch 使用相同样本、输入尺寸、seed、六步 distilled 推理和 CFG=1。

输出：

- `samples.json`：固定抽取的四行、prompt、路径、输入文件哈希和参数。
- `run.json`：LoRA/评分器哈希与执行参数。
- `row-N/`：参考图、目标图、每个 epoch 生成图和对齐人脸。
- `scores.csv`：逐 epoch、逐样本的生成图对身份参考图 ArcFace 余弦相似度，以及检测失败原因。
- `summary.json`：有效数量、有效样本均值和四样本完整均值。
- `similarity.svg`：四条样本曲线与完整四样本均值曲线。无人脸、多脸、小脸或非有限评分留空，均值曲线只在四个样本全部有效时绘制，以免不同分母造成误读。

已有结果目录禁止覆盖，复跑使用新的 `--output`。抽样不根据人脸评分筛选或替换样本。四个训练样本只用于观察拟合过程，不能据此判断未见身份或测试集泛化能力。

验证默认先运行一次不加载任何 LoRA 的基础模型，使用完全相同的四个样本、seed 和推理配置，保存为 `row-N/base.png` 和 `base_aligned.png`。CSV 中该结果的 `checkpoint=base`、`epoch` 留空；JSON 中 `epoch=null`，与 `epoch-0` 区分。SVG 横轴增加 `Base`，并在四个基础模型分数均有效时绘制基础模型均值虚线。相较原流程总计增加四张生成图，无需额外参数。
