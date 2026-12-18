"""MiniMax-H3-Image reference-to-image LoRA training with optional ArcFace FaceID loss.

The target image remains the SFT supervision; ``--faceid_reference_key`` points to the
identity reference (normally the metadata ``edit_image`` column). FaceID is computed on
a differentiable x0 estimate, so the target image embedding is never used as a constant loss.
"""
import argparse, contextlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from types import SimpleNamespace
import torch, accelerate
from PIL import Image
from diffsynth.core import UnifiedDataset
from diffsynth.core.data.operators import *
from diffsynth.diffusion import *
from diffsynth.pipelines.minimax_h3_image import MiniMaxH3ImagePipeline, ModelConfig
from diffsynth.extensions.faceid.arcface import load_arcface, identity_embedding, file_sha256
from diffsynth.extensions.faceid.alignment import estimate_alignment, align_faces
from diffsynth.extensions.faceid.image_loss import faceid_flow_match_loss
from train import MiniMaxH3ImageTrainingModule, minimax_h3_image_parser

class FaceIDMiniMaxTrainingModule(MiniMaxH3ImageTrainingModule):
    def __init__(self, *args, faceid_config, **kwargs):
        super().__init__(*args, **kwargs)
        self.faceid_config = faceid_config
        self.__dict__["faceid_teacher"] = None

    def _annotate_reference(self, reference, target):
        """Cache reference identity embedding and target-image crop geometry separately."""
        import numpy as np
        from insightface.model_zoo import get_model
        detector = get_model(self.faceid_config.faceid_detector_path, providers=['CPUExecutionProvider'])
        detector.prepare(ctx_id=-1, input_size=(640, 640), det_thresh=self.faceid_config.faceid_det_threshold)

        def detect_matrix(image):
            rgb = np.asarray(image.convert('RGB')).copy()
            boxes, points = detector.detect(rgb[:, :, ::-1].copy(), max_num=0)
            if points is None or len(boxes) != 1:
                return rgb, None
            if min(boxes[0][2]-boxes[0][0], boxes[0][3]-boxes[0][1]) < self.faceid_config.faceid_min_face_size:
                return rgb, None
            return rgb, estimate_alignment(points[0]).unsqueeze(0)

        ref_rgb, ref_matrix = detect_matrix(reference)
        target_rgb, target_matrix = detect_matrix(target)
        valid = ref_matrix is not None and target_matrix is not None
        if not valid:
            return {"version": 2, "reference_valid": False, "reference_embedding": torch.zeros(512),
                    "alignment_matrix": torch.zeros(1, 2, 3), "reference_size": reference.size,
                    "target_size": target.size, "model_sha256": file_sha256(self.faceid_config.faceid_weights)}
        device = self.pipe.device
        teacher = load_arcface(self.faceid_config.faceid_weights, device)
        pixels = torch.from_numpy(ref_rgb).permute(2,0,1).float().div(127.5).sub(1).unsqueeze(0).to(device)
        with torch.no_grad():
            emb = identity_embedding(teacher, align_faces(pixels, ref_matrix.to(device)))[0].cpu()
        return {"version": 2, "reference_valid": True, "reference_embedding": emb,
                "alignment_matrix": target_matrix, "reference_size": reference.size,
                "target_size": target.size, "model_sha256": file_sha256(self.faceid_config.faceid_weights)}

    def forward(self, data, inputs=None):
        if self.task == 'sft:data_process':
            payload = super().forward(data, inputs)
            ref = data.get(self.faceid_config.faceid_reference_key)
            if ref is None:
                raise ValueError(f"Missing FaceID reference key: {self.faceid_config.faceid_reference_key}")
            target = data.get('image')
            if target is None:
                raise ValueError('FaceID cache extraction requires the target image under the image key')
            payload[0]['faceid'] = self._annotate_reference(ref, target)
            return payload
        if inputs is None or 'faceid' not in inputs[0]:
            raise ValueError('FaceID training requires a cache made with task=sft:data_process')
        ann = inputs[0]['faceid']
        if ann.get('version') != 2:
            raise ValueError('FaceID cache version is obsolete; rebuild sft:data_process so target-image face alignment is cached')
        if ann.get('model_sha256') != file_sha256(self.faceid_config.faceid_weights):
            raise ValueError('FaceID cache/model fingerprint mismatch; rebuild the cache')
        if self.faceid_teacher is None:
            self.__dict__["faceid_teacher"] = load_arcface(self.faceid_config.faceid_weights, self.pipe.device)
        shared = {k:v for k,v in inputs[0].items() if k != 'faceid'}
        # Execution settings belong to this run, not the preprocessing cache.
        # In particular, allow CPU activation offload on existing caches.
        shared['use_gradient_checkpointing'] = self.use_gradient_checkpointing
        shared['use_gradient_checkpointing_offload'] = self.use_gradient_checkpointing_offload
        inputs = (shared, inputs[1], inputs[2])
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        result = faceid_flow_match_loss(self.pipe, self.faceid_teacher, ann, self.faceid_config,
                                        **{**inputs[0], **inputs[1]})
        return result

def main():
    parser = minimax_h3_image_parser()
    parser.add_argument('--faceid_weights', required=True, help='ArcFace iResNet100 backbone.pth')
    parser.add_argument('--faceid_detector_path', default=None, help='SCRFD detection ONNX used during cache extraction')
    parser.add_argument('--faceid_reference_key', default='edit_image', help='metadata key containing identity reference image')
    parser.add_argument('--faceid_weight', type=float, default=0.05)
    parser.add_argument('--faceid_decode_max_size', type=int, default=None, help='Removed; latent resizing is no longer supported')
    parser.add_argument('--faceid_decode_checkpoint', action=argparse.BooleanOptionalAction, default=True,
                        help='Checkpoint VAE tiles and decoder blocks at original resolution')
    parser.add_argument('--faceid_det_threshold', type=float, default=0.6)
    parser.add_argument('--faceid_min_face_size', type=int, default=48)
    parser.add_argument('--faceid_sigma_min', type=float, default=0.1)
    parser.add_argument('--faceid_sigma_max', type=float, default=0.55)
    args = parser.parse_args()
    if args.faceid_decode_max_size is not None:
        parser.error("Remove --faceid_decode_max_size: FaceID now always decodes at original resolution")
    if not 0 <= args.faceid_sigma_min < args.faceid_sigma_max <= 1:
        parser.error('Require 0 <= faceid_sigma_min < faceid_sigma_max <= 1')
    if args.task not in ('sft:data_process','sft:train'):
        parser.error('FaceID supports only sft:data_process and sft:train')
    if not args.model_paths and not args.model_id_with_origin_paths:
        parser.error('No base model was supplied; add --model_id_with_origin_paths or --model_paths')
    # FaceID backpropagates through the MiniMax VAE decoder. Disk-offloaded VAE
    # modules are meta-initialized and cannot be safely deep-copied by the VRAM
    # wrapper during autograd decoding. Keep the VAE resident for this training mode.
    if args.task == 'sft:train' and args.offload_models and ':vae/' in args.offload_models:
        parser.error('FaceID training requires the MiniMax VAE to stay resident; remove the :vae/ entry from --offload_models')
    if args.task == 'sft:train' and args.enable_model_cpu_offload:
        parser.error('FaceID training requires the VAE to stay resident; do not use --enable_model_cpu_offload')
    if args.task == 'sft:data_process' and not args.faceid_detector_path:
        parser.error('sft:data_process requires --faceid_detector_path')
    if args.task == 'sft:data_process' and args.faceid_reference_key not in args.data_file_keys.split(','):
        parser.error(f'Add {args.faceid_reference_key} to --data_file_keys for cache extraction')
    config = SimpleNamespace(**vars(args))
    accelerator = accelerate.Accelerator(gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)])
    dataset = UnifiedDataset(base_path=args.dataset_base_path, metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat, data_file_keys=args.data_file_keys.split(','),
        main_data_operator=UnifiedDataset.default_image_operator(base_path=args.dataset_base_path,
            max_pixels=args.max_pixels, min_pixels=args.min_pixels, height=args.height, width=args.width,
            height_division_factor=32, width_division_factor=32))
    model = FaceIDMiniMaxTrainingModule(model_paths=args.model_paths, model_id_with_origin_paths=args.model_id_with_origin_paths,
        processor_path=args.processor_path, trainable_models=args.trainable_models, lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules, lora_rank=args.lora_rank, lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path, preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing, use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs, fp8_models=args.fp8_models, offload_models=args.offload_models, quant_options=args.quant_options,
        resume_from_checkpoint=args.resume_from_checkpoint, remove_prefix_in_ckpt=args.remove_prefix_in_ckpt, task=args.task,
        device='cpu' if (args.initialize_model_on_cpu or args.enable_model_cpu_offload) else accelerator.device, faceid_config=config)
    logger = ModelLogger(args.output_path, remove_prefix_in_ckpt=args.remove_prefix_in_ckpt, enable_tensorboard_log=args.enable_tensorboard_log,
        enable_swanlab_log=args.enable_swanlab_log, swanlab_project=args.swanlab_project, enable_wandb_log=args.enable_wandb_log,
        wandb_project=args.wandb_project, enable_csv_log=args.enable_csv_log)
    launcher = launch_data_process_task if args.task == 'sft:data_process' else launch_training_task
    launcher(accelerator, dataset, model, logger, args=args)

if __name__ == '__main__':
    main()
