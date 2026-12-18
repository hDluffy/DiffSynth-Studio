#!/usr/bin/env bash
set -euo pipefail
export DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-$PWD/models}"

# Run from the DiffSynth-Studio repository root.
DATA_ROOT=${DATA_ROOT:-data/myset}
METADATA=${METADATA:-$DATA_ROOT/metadata.csv}
CACHE_ROOT=${CACHE_ROOT:-models/train/h3-faceid-cache}
OUTPUT_ROOT=${OUTPUT_ROOT:-models/train/h3-faceid-lora}
ARCFACE_WEIGHTS=${ARCFACE_WEIGHTS:-models/arcface/backbone.pth}
SCRFD_MODEL=${SCRFD_MODEL:-models/scrfd/det_10g.onnx}
MODEL_SPEC='MiniMax/MiniMax-H3:FL2VA/text_encoder/model*.safetensors,MiniMax/MiniMax-H3-Image:transformer/model*.safetensors,MiniMax/MiniMax-H3-Image:pdd_fused_heads.safetensors,MiniMax/MiniMax-H3-Image:vae/diffusion_pytorch_model.safetensors'
LORA_TARGETS='attn.qkv_proj,attn.out_proj,mlp.fc1,mlp.fc2'

mkdir -p models/train

# Stage 1: cache target latents and reference FaceID features.
accelerate launch examples/minimax_h3_image/model_training/train_faceid.py \
  --dataset_base_path "$DATA_ROOT" --dataset_metadata_path "$METADATA" \
  --data_file_keys image,edit_image --extra_inputs edit_image \
  --max_pixels 16777216 --min_pixels 4194304 --dataset_repeat 1 \
  --model_id_with_origin_paths "$MODEL_SPEC" --learning_rate 1e-4 --num_epochs 1 \
  --remove_prefix_in_ckpt pipe.dit. --output_path "$CACHE_ROOT" \
  --lora_base_model dit --lora_target_modules "$LORA_TARGETS" --lora_rank 32 \
  --use_gradient_checkpointing --task sft:data_process \
  --faceid_weights "$ARCFACE_WEIGHTS" --faceid_detector_path "$SCRFD_MODEL" \
  --faceid_reference_key edit_image \
  --offload_models 'MiniMax/MiniMax-H3-Image:transformer/model*.safetensors,MiniMax/MiniMax-H3-Image:pdd_fused_heads.safetensors'

# Stage 2: train LoRA from the cache. The detector is not needed here.
accelerate launch examples/minimax_h3_image/model_training/train_faceid.py \
  --dataset_base_path "$CACHE_ROOT" --data_file_keys image --dataset_repeat 50 \
  --model_id_with_origin_paths "$MODEL_SPEC" --learning_rate 1e-4 --num_epochs 5 \
  --remove_prefix_in_ckpt pipe.dit. --output_path "$OUTPUT_ROOT" \
  --lora_base_model dit --lora_target_modules "$LORA_TARGETS" --lora_rank 32 \
  --use_gradient_checkpointing --task sft:train \
  --faceid_weights "$ARCFACE_WEIGHTS" --faceid_weight 0.05 \
  --faceid_sigma_min 0.1 --faceid_sigma_max 0.55 \
  --faceid_decode_checkpoint --enable_tensorboard_log \
  --offload_models 'MiniMax/MiniMax-H3:FL2VA/text_encoder/model*.safetensors'

echo "FaceID LoRA training complete: $OUTPUT_ROOT"
