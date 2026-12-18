import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from diffsynth.extensions.faceid.image_loss import faceid_flow_match_loss
from diffsynth.diffusion.flow_match import FlowMatchScheduler


class SigmaGateTest(unittest.TestCase):
    def test_all_six_steps(self):
        scheduler = FlowMatchScheduler('MiniMax-H3-Image')
        scheduler.set_timesteps(6, training=True, distilled=True)
        scheduler.linear_timesteps_weights.fill_(1)
        for index, sigma in enumerate(scheduler.sigmas):
            parameter = torch.nn.Parameter(torch.tensor(0.1))
            calls = []
            def decode(x, **kwargs):
                calls.append(True)
                return x
            vae = SimpleNamespace(latents_mean=torch.zeros(3), latents_std=torch.ones(3),
                                  spatial_compression_ratio=1, decode=decode)
            pipe = SimpleNamespace(scheduler=scheduler, torch_dtype=torch.float32, device='cpu',
                                   in_iteration_models=(), vae=vae,
                                   model_fn=lambda **kwargs: parameter * kwargs['latents'])
            config = SimpleNamespace(faceid_weight=.05, faceid_sigma_min=.1, faceid_sigma_max=.55,
                                     faceid_decode_max_size=512)
            annotation = dict(reference_valid=True, alignment_matrix=torch.tensor([[[1.,0,0],[0,1.,0]]]),
                              reference_embedding=torch.tensor([[1.,0,0]]))
            def embedding(model, faces):
                return torch.nn.functional.normalize(faces.mean((-1,-2)), dim=-1)
            with patch('torch.randint', return_value=torch.tensor([index])), patch(
                    'diffsynth.extensions.faceid.image_loss.identity_embedding', side_effect=embedding):
                result = faceid_flow_match_loss(pipe, None, annotation, config,
                                               input_latents=torch.rand(1,3,1,112,112))
            active = .1 <= float(sigma) <= .55
            self.assertEqual(bool(calls), active)
            self.assertEqual('faceid/cosine' in result['metrics'], active)
            self.assertEqual(active, index in (4, 5))
            if active:
                self.assertAlmostEqual(float(result['metrics']['loss/faceid'] + result['metrics']['faceid/cosine']), 1., places=6)
            else:
                torch.testing.assert_close(result['loss'], result['metrics']['loss/fm'])
            result['loss'].backward()
            self.assertTrue(torch.isfinite(parameter.grad))


if __name__ == '__main__':
    unittest.main()
