"""Oracle-x0 VAE diagnostic. Does not evaluate a trained DiT prediction."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from diffsynth.pipelines.minimax_h3_image import MiniMaxH3ImagePipeline, ModelConfig
from diffsynth.extensions.faceid.arcface import load_arcface, identity_embedding
from diffsynth.extensions.faceid.alignment import align_faces
from diffsynth.extensions.faceid.image_loss import faceid_flow_match_loss


def save(x, path):
    Image.fromarray((x[0].detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy()*255).round().astype('uint8')).save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache', default='models/train/h3-faceid-cache/0/0.pth')
    p.add_argument('--vae', default='models/MiniMax/MiniMax-H3-Image/vae/diffusion_pytorch_model.safetensors')
    p.add_argument('--arcface', default='models/arcface/backbone.pth')
    p.add_argument('--output', default='models/train/faceid-vae-test')
    a = p.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    shared = torch.load(a.cache, map_location='cpu', weights_only=False)[0]
    ann = shared['faceid']; assert ann['version'] == 2
    pipe = MiniMaxH3ImagePipeline.from_pretrained(device='cuda:0', torch_dtype=torch.bfloat16,
        model_configs=[ModelConfig(path=a.vae)], processor_config=None)
    pipe.vae.eval().requires_grad_(False)
    pipe.scheduler.set_timesteps(6, training=True, distilled=True)
    pipe.scheduler.linear_timesteps_weights.fill_(1)
    teacher = load_arcface(a.arcface, 'cuda:0')
    clean = shared['input_latents'].to('cuda:0', torch.bfloat16)
    pipe.in_iteration_models = ()
    report = dict(kind='oracle velocity; not trained DiT', cache=a.cache, latent_shape=list(clean.shape), results=[])
    # Supply the true training velocity to isolate decoder and alignment from prediction error.
    for size in [100000]:
        for index in [4, 5]:
            prefix = out / f"{'full' if size == 100000 else size}_sigma_{float(pipe.scheduler.sigmas[index]):.4f}"
            capture = {}
            original_target = pipe.scheduler.training_target
            def model_fn(**kw):
                sigma = pipe.scheduler.sigmas[index].to(clean.device)
                pred = (kw['latents'].float() - clean.float()) / sigma
                capture['x0_error'] = float((kw['latents'].float() - sigma*pred-clean.float()).abs().max())
                return pred
            pipe.model_fn = model_fn
            def alignment(images, matrices):
                save((images+1)/2, str(prefix)+'_decoded.png')
                faces = align_faces(images, matrices)
                save((faces+1)/2, str(prefix)+'_aligned.png')
                return faces
            config = SimpleNamespace(faceid_sigma_min=.1, faceid_sigma_max=.55, faceid_weight=.05,
                                     faceid_decode_checkpoint=True)
            torch.manual_seed(42)
            with torch.no_grad(), patch('torch.randint', return_value=torch.tensor([index])), patch(
                    'diffsynth.extensions.faceid.image_loss.align_faces', side_effect=alignment):
                result = faceid_flow_match_loss(pipe, teacher, ann, config, input_latents=clean)
            row = dict(size='full' if size == 100000 else size, sigma=float(pipe.scheduler.sigmas[index]),
                       cosine=float(result['metrics']['faceid/cosine']), x0_max_error=capture['x0_error'])
            report['results'].append(row)
            (out/'report.json').write_text(json.dumps(report, indent=2))
            print(row, flush=True)

if __name__ == '__main__':
    main()
