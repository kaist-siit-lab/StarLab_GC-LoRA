"""CPU-only mathematical checks. No pretrained model, network, training or eval."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from sg_utils import TrainableEMA, dual_condition, predict_x0, replace_patches


class SGMathTests(unittest.TestCase):
    def test_replace_endpoints(self):
        source = torch.zeros(2, 4, 8, 8)
        replacement = torch.full_like(source, 7)
        for ratio, expected in [(0.0, source), (1.0, replacement)]:
            result, mask = replace_patches(source, replacement, replace_ratio=ratio)
            self.assertTrue(torch.equal(result, expected))
            self.assertEqual(mask.shape, (2, 1, 8, 8))

    def test_replace_probability_and_patch_shape(self):
        torch.manual_seed(8)
        source = torch.zeros(32, 4, 64, 64)
        replacement = torch.ones_like(source)
        result, mask = replace_patches(source, replacement, patch_size=2, replace_ratio=0.2)
        # A blend would contain 0.2; replacement may contain ONLY 0 or 1.
        self.assertEqual(set(result.unique().tolist()), {0.0, 1.0})
        self.assertTrue(torch.equal(mask[:, :, ::2, ::2], mask[:, :, 1::2, 1::2]))
        self.assertTrue(torch.equal(mask[:, :, ::2, ::2], mask[:, :, ::2, 1::2]))
        self.assertTrue(torch.equal(result[:, 0], result[:, 3]))
        self.assertTrue(0.19 < mask.float().mean().item() < 0.21)

    def test_two_independent_conditions(self):
        first = dual_condition(torch.tensor([1 / 7.5]), torch.tensor([0.25]))
        beta_changed = dual_condition(torch.tensor([0.5]), torch.tensor([0.25]))
        alpha_changed = dual_condition(torch.tensor([1 / 7.5]), torch.tensor([0.8]))
        self.assertEqual(first.shape, (1, 1024))
        self.assertTrue(torch.isfinite(first).all())
        self.assertTrue(torch.equal(first[:, 512:], beta_changed[:, 512:]))
        self.assertFalse(torch.equal(first[:, :512], beta_changed[:, :512]))
        self.assertTrue(torch.equal(first[:, :512], alpha_changed[:, :512]))
        self.assertFalse(torch.equal(first[:, 512:], alpha_changed[:, 512:]))

    def test_x0_reconstruction(self):
        torch.manual_seed(2)
        clean, noise = torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8)
        a = torch.tensor([0.2, 0.8])[:, None, None, None]
        noisy = a.sqrt() * clean + (1 - a).sqrt() * noise
        scheduler = SimpleNamespace(alphas_cumprod=torch.tensor([0.2, 0.8]))
        reconstructed = predict_x0(noisy, noise, torch.tensor([0, 1]), scheduler)
        torch.testing.assert_close(reconstructed, clean, atol=1e-6, rtol=1e-5)

    def test_ema_export_restores_live_weights_and_excludes_frozen(self):
        model = torch.nn.Linear(2, 1)
        model.bias.requires_grad_(False)
        with torch.no_grad():
            model.weight.fill_(1)
        ema = TrainableEMA(model, decay=0.5)
        self.assertEqual(set(ema.shadow), {"weight"})
        with torch.no_grad():
            model.weight.fill_(3)
        ema.update(model)
        with ema.average_parameters(model):
            torch.testing.assert_close(model.weight, torch.full_like(model.weight, 2))
        torch.testing.assert_close(model.weight, torch.full_like(model.weight, 3))
        restored = TrainableEMA(model)
        restored.load_state_dict(ema.state_dict())
        torch.testing.assert_close(restored.shadow["weight"], ema.shadow["weight"])


if __name__ == "__main__":
    unittest.main()
