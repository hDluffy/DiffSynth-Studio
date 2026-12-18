import unittest
import torch
from diffsynth.models.minimax_h3_image_vae import MiniMaxH3ImageVAE, ViT2DDecoder


class CheckpointTest(unittest.TestCase):
    def test_tiled_outputs_and_input_gradients(self):
        torch.manual_seed(8)
        # Exercise production tiling/stitching and checkpoint paths with a small decoder.
        vae = MiniMaxH3ImageVAE.__new__(MiniMaxH3ImageVAE)
        torch.nn.Module.__init__(vae)
        vae.spatial_compression_ratio = 2
        vae.tile_size = 16
        vae.tile_overlap_min = 4
        vae.post_quant_conv = torch.nn.Conv2d(3, 3, 1)
        vae.decoder = ViT2DDecoder(patch_size=2, in_channels=3, num_layers=2,
                                          heads=2, dim_head=16)
        vae.eval().requires_grad_(False)
        source = torch.randn(1, 3, 12, 12)
        results = []
        for enabled in [False, True]:
            x = source.clone().requires_grad_()
            y = vae.decode(x, tile_decode_batch_size=1, use_gradient_checkpointing=enabled)
            y.square().mean().backward()
            results.append((y.detach(), x.grad))
        for a, b in zip(*results):
            torch.testing.assert_close(a, b)
        self.assertGreater(results[1][1].abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in vae.parameters()))


if __name__ == '__main__':
    unittest.main()
