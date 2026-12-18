"""Face identity supervision for single-image flow matching."""
import torch
from .alignment import align_faces
from .arcface import identity_embedding


def faceid_flow_match_loss(pipe, auxiliary, annotation, config, **inputs):
    max_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))
    timestep_id = torch.randint(min_boundary, max_boundary, (1,))
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
    clean = inputs["input_latents"]
    noise = torch.randn_like(clean) * inputs.get("noise_scale", 1.0)
    noisy = pipe.scheduler.add_noise(clean, noise, timestep)
    inputs["latents"] = noisy
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    prediction = pipe.model_fn(**models, **inputs, timestep=timestep)
    target = pipe.scheduler.training_target(clean, noise, timestep)
    fm = torch.nn.functional.mse_loss(prediction.float(), target.float()) * pipe.scheduler.training_weight(timestep)
    weight = float(config.faceid_weight)
    identity = fm.detach().new_zeros(())
    cosine = fm.detach().new_zeros(())
    sigma = pipe.scheduler.sigmas[timestep_id].to(device=pipe.device, dtype=torch.float32)
    eligible = config.faceid_sigma_min <= sigma.item() <= config.faceid_sigma_max
    active = eligible and bool(annotation.get("reference_valid", False)) and weight > 0
    if active:
        # Flow matching x0 estimate; keep the graph through the VAE and ArcFace teacher.
        estimated = noisy.float() - sigma.reshape(1, 1, 1, 1, 1) * prediction.float()
        estimated = estimated[:, :, 0]
        vae = pipe.vae
        mean = vae.latents_mean.to(pipe.device, torch.float32).view(1, -1, 1, 1)
        std = vae.latents_std.to(pipe.device, torch.float32).view(1, -1, 1, 1)
        pixels = vae.decode(estimated * std + mean, tiling=True, tile_decode_batch_size=1,
                            use_gradient_checkpointing=getattr(config, "faceid_decode_checkpoint", True))
        pixel_mean = torch.tensor((0.485, 0.456, 0.406), device=pipe.device).view(1, 3, 1, 1)
        pixel_std = torch.tensor((0.229, 0.224, 0.225), device=pipe.device).view(1, 3, 1, 1)
        # ArcFace expects aligned RGB in [-1, 1], matching the cache annotator
        # and test_faceid.py. Keep this conversion inside the graph.
        pixels = (pixels.float() * pixel_std + pixel_mean).clamp(0, 1)
        pixels = pixels * 2.0 - 1.0
        matrix = annotation["alignment_matrix"].to(pipe.device, torch.float32).clone()
        face = align_faces(pixels, matrix.expand(pixels.shape[0], -1, -1))
        embedding = identity_embedding(auxiliary, face)
        reference = annotation["reference_embedding"].to(pipe.device, torch.float32).expand_as(embedding)
        cosine = (embedding * reference).sum(-1).mean()
        identity = (1 - cosine).mean()
    total = fm + weight * identity
    metrics = {"loss/fm": fm.detach(), "loss/total": total.detach(),
               "loss/faceid_weighted": (weight * identity).detach(),
               "faceid/active": float(active), "faceid/eligible": float(eligible),
               "faceid/sigma": sigma.detach(), "faceid/weight": weight,
               "faceid/valid_samples": float(active)}
    # Sparse metrics: an inactive sample has no measured identity similarity.
    if active:
        metrics.update({"loss/faceid": identity.detach(), "faceid/cosine": cosine.detach(),
                        f"faceid/cosine_sigma_{sigma.item():.4f}": cosine.detach()})
    return {"loss": total, "metrics": metrics}
