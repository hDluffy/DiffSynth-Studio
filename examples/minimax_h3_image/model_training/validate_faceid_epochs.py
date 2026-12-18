"""Compare epoch LoRAs on four fixed training samples (ArcFace cosine similarity).

Run with --prepare_only to inspect the selection before loading any models.
The training samples measure memorization/progress, not held-out generalization.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def discover_epochs(directory):
    found = []
    for path in Path(directory).glob('epoch-*.safetensors'):
        match = re.fullmatch(r'epoch-(\d+)\.safetensors', path.name)
        if match:
            found.append((int(match[1]), path.resolve()))
    found.sort()
    if not found:
        raise ValueError(f'No epoch-N.safetensors in {directory}')
    if len({epoch for epoch, _ in found}) != len(found):
        raise ValueError('Duplicate epoch numbers')
    return found


def select_samples(metadata, base, seed):
    with open(metadata, encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 4:
        raise ValueError('Need at least 4 metadata rows')
    samples = []
    for index in sorted(random.Random(seed).sample(range(len(rows)), 4)):
        row = rows[index]
        sample = {'row_index': index, 'sample_id': f'row-{index}', 'prompt': row['prompt']}
        for key in ('image', 'edit_image'):
            if not row.get(key):
                raise ValueError(f'Row {index}: missing {key}')
            path = (Path(base) / row[key]).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            sample[key] = str(path)
            sample[key + '_sha256'] = sha256(path)
        samples.append(sample)
    return samples


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def save_results(output, records, samples):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fields = ['epoch', 'checkpoint', 'sample_id', 'seed', 'status', 'similarity', 'generated_image']
    with (output / 'scores.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    epochs = sorted({r['epoch'] for r in records if r['epoch'] is not None})
    if any(r['epoch'] is None for r in records):
        epochs.insert(0, None)
    # None identifies the unmodified base model, not a training epoch.
    positions = {epoch: index for index, epoch in enumerate(epochs)}
    xs = list(positions.values())
    summary = []
    for epoch in epochs:
        values = [r['similarity'] for r in records if r['epoch'] == epoch and r['similarity'] is not None]
        summary.append({'epoch': epoch, 'valid_count': len(values), 'total_count': 4,
                        'mean_valid': sum(values) / len(values) if values else None,
                        'mean_all_four': sum(values) / 4 if len(values) == 4 else None})
    write_json(output / 'summary.json', summary)
    fig, ax = plt.subplots(figsize=(10, 6))
    for sample in samples:
        rows = {r['epoch']: r for r in records if r['sample_id'] == sample['sample_id']}
        ax.plot(xs, [rows[e]['similarity'] if e in rows and rows[e]['similarity'] is not None else float('nan')
                         for e in epochs], 'o-', alpha=.65, label=sample['sample_id'])
    ax.plot(xs, [r['mean_all_four'] if r['mean_all_four'] is not None else float('nan') for r in summary],
            'ko-', linewidth=2.5, label='Mean (all 4 valid)')
    baseline = next((r['mean_all_four'] for r in summary if r['epoch'] is None), None)
    if baseline is not None:
        ax.axhline(baseline, color='gray', linestyle='--', label='Base model mean')
    for row in summary:
        if row['mean_valid'] is not None:
            ax.annotate(f"{row['valid_count']}/4 valid", (positions[row['epoch']], row['mean_valid']),
                        xytext=(0, 10), textcoords='offset points', ha='center', fontsize=8)
    ax.set(xlabel='Checkpoint epoch (filename index)', ylabel='ArcFace cosine similarity',
           title='Fixed training samples: generated vs identity reference', ylim=(-1.05, 1.05))
    ax.set_xticks(xs, ['Base' if e is None else str(e) for e in epochs])
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / 'similarity.svg', format='svg')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lora_dir', required=True)
    parser.add_argument('--dataset_base_path', default='data/mv-pairs')
    parser.add_argument('--dataset_metadata_path', default='data/mv-pairs/metadata.csv')
    parser.add_argument('--output', default='models/train/faceid-epoch-validation')
    parser.add_argument('--sample_seed', type=int, default=42)
    parser.add_argument('--seed', type=int, default=42, help='Same generation seed across epochs')
    parser.add_argument('--max_pixels', type=int, default=16777216)
    parser.add_argument('--min_pixels', type=int, default=4194304)
    parser.add_argument('--height', type=int)
    parser.add_argument('--width', type=int)
    parser.add_argument('--lora_scale', type=float, default=1.0)
    parser.add_argument('--faceid_weights', default='models/arcface/backbone.pth')
    parser.add_argument('--detector', default='models/scrfd/det_10g.onnx')
    parser.add_argument('--det_threshold', type=float, default=.6)
    parser.add_argument('--min_face_size', type=int, default=48)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--prepare_only', action='store_true')
    args = parser.parse_args()
    if (args.height is None) != (args.width is None):
        parser.error('Specify both --height and --width')
    epochs = discover_epochs(args.lora_dir)
    samples = select_samples(args.dataset_metadata_path, args.dataset_base_path, args.sample_seed)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'metadata_sha256': sha256(args.dataset_metadata_path), 'samples': samples,
                'settings': {k: v for k, v in vars(args).items() if k not in ('prepare_only', 'lora_dir', 'output')}}
    manifest_path = output / 'samples.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('Selection/settings changed. Use a new --output directory.')
    write_json(manifest_path, manifest)
    print(f'Selected rows: {[s["row_index"] for s in samples]}; epochs: {[e for e, _ in epochs]}', flush=True)
    if args.prepare_only:
        return
    if (output / 'scores.csv').exists():
        raise ValueError('Results already exist; use a new --output directory to avoid overwriting them.')

    import matplotlib
    matplotlib.use('Agg')
    import numpy as np
    import torch
    from PIL import Image
    from insightface.model_zoo import get_model
    from diffsynth.core import UnifiedDataset
    from diffsynth.pipelines.minimax_h3_image import MiniMaxH3ImagePipeline, ModelConfig
    from diffsynth.extensions.faceid.arcface import load_arcface, identity_embedding
    from diffsynth.extensions.faceid.alignment import estimate_alignment, align_faces

    detector = get_model(args.detector, providers=['CPUExecutionProvider'])
    detector.prepare(ctx_id=-1, input_size=(640, 640), det_thresh=args.det_threshold)
    # CPU scoring keeps the teacher out of the inference GPU's memory budget.
    teacher = load_arcface(args.faceid_weights, 'cpu')

    @torch.no_grad()
    def embedding(image, crop_path):
        rgb = np.asarray(image.convert('RGB')).copy()
        boxes, points = detector.detect(rgb[:, :, ::-1].copy(), max_num=0)
        count = 0 if boxes is None else len(boxes)
        if points is None or count != 1:
            return None, f'face_count_{count}'
        box = boxes[0]
        if min(box[2] - box[0], box[3] - box[1]) < args.min_face_size:
            return None, 'face_too_small'
        matrix = estimate_alignment(points[0]).unsqueeze(0)
        pixels = torch.from_numpy(rgb).permute(2, 0, 1).float().div(127.5).sub(1).unsqueeze(0)
        crop = align_faces(pixels, matrix)
        Image.fromarray(((crop[0].clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).numpy()).save(crop_path)
        return identity_embedding(teacher, crop)[0], 'ok'

    operator = UnifiedDataset.default_image_operator(
        base_path='', max_pixels=args.max_pixels, min_pixels=args.min_pixels,
        height=args.height, width=args.width, height_division_factor=32, width_division_factor=32)
    prepared = []
    for sample in samples:
        folder = output / sample['sample_id']
        folder.mkdir(exist_ok=True)
        reference = operator(sample['edit_image'])
        target = operator(sample['image'])
        reference.save(folder / 'reference.png')
        target.save(folder / 'target.png')
        ref_embedding, status = embedding(reference, folder / 'reference_aligned.png')
        prepared.append((sample, reference, target.size, ref_embedding, status))

    # Native BF16, with text encoder CPU offload; no lossy quantization.
    text_offload = dict(offload_dtype=torch.bfloat16, offload_device='cpu',
                        onload_dtype=torch.bfloat16, onload_device='cpu',
                        preparing_dtype=torch.bfloat16, preparing_device=args.device,
                        computation_dtype=torch.bfloat16, computation_device=args.device)
    pipe = MiniMaxH3ImagePipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device=args.device,
        model_configs=[
            ModelConfig(model_id='MiniMax/MiniMax-H3', origin_file_pattern='FL2VA/text_encoder/model*.safetensors', **text_offload),
            ModelConfig(model_id='MiniMax/MiniMax-H3-Image', origin_file_pattern='transformer/model*.safetensors'),
            ModelConfig(model_id='MiniMax/MiniMax-H3-Image', origin_file_pattern='pdd_fused_heads.safetensors'),
            ModelConfig(model_id='MiniMax/MiniMax-H3-Image', origin_file_pattern='vae/diffusion_pytorch_model.safetensors'),
        ],
        processor_config=ModelConfig(model_id='MiniMax/MiniMax-H3-Image', origin_file_pattern='processor/'))
    pipe.dit = pipe.enable_lora_hot_loading(pipe.dit)
    write_json(output / 'run.json', {'args': vars(args), 'arcface_sha256': sha256(args.faceid_weights),
                                   'detector_sha256': sha256(args.detector),
                                   'torch_version': torch.__version__,
                                   'inference': {'steps': 6, 'cfg_scale': 1, 'distilled': True},
                                   'base_model_baseline': True,
                                   'checkpoints': [{'epoch': e, 'path': str(p), 'sha256': sha256(p)} for e, p in epochs]})
    records = []
    for epoch, checkpoint in [(None, None), *epochs]:
        pipe.clear_lora(verbose=0)
        label = 'base' if checkpoint is None else f'epoch-{epoch}'
        checkpoint_name = 'base' if checkpoint is None else str(checkpoint)
        if checkpoint is not None:
            pipe.load_lora(pipe.dit, str(checkpoint), alpha=args.lora_scale, hotload=True)
            patched = sum(bool(getattr(m, 'lora_A_weights', [])) for m in pipe.dit.modules())
            if not patched:
                raise ValueError(f'No LoRA layers matched: {checkpoint}')
        for sample, reference, (width, height), ref_embedding, ref_status in prepared:
            folder = output / sample['sample_id']
            image_path = folder / f'{label}.png'
            try:
                image = pipe(prompt=sample['prompt'], edit_image=[reference.copy()], height=height, width=width,
                             min_generation_area=1024, seed=args.seed, cfg_scale=1,
                             num_inference_steps=6, distilled=True, tile_decode_batch_size=1)
            except Exception as error:
                records.append(dict(epoch=epoch, checkpoint=checkpoint_name, sample_id=sample['sample_id'],
                                    seed=args.seed, status=f'inference_error: {error}', similarity=None,
                                    generated_image=''))
                save_results(output, records, samples)
                raise
            image.save(image_path)
            generated_embedding, status = embedding(image, folder / f'{label}_aligned.png')
            score = None
            if ref_embedding is None:
                status = 'reference_' + ref_status
            elif generated_embedding is not None:
                score = float((ref_embedding * generated_embedding).sum())
                if not math.isfinite(score):
                    score, status = None, 'nonfinite_embedding'
            records.append(dict(epoch=epoch, checkpoint=checkpoint_name, sample_id=sample['sample_id'],
                                seed=args.seed, status=status, similarity=score, generated_image=str(image_path)))
            save_results(output, records, samples)
            print(f'{label} {sample["sample_id"]}: {status}, cosine={score}', flush=True)
    pipe.clear_lora(verbose=0)
    print(f'Saved scores.csv, summary.json and similarity.svg to {output}')


if __name__ == '__main__':
    main()
