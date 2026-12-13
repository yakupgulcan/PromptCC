import unittest

try:
    import numpy as np
    import torch
except ImportError:
    raise unittest.SkipTest('Requires the training environment with NumPy and PyTorch.')

from harmonic import harmonic_smooth, shared_laplacian


def reference_structural(feat1, feat2, alpha):
    """Direct port of the MATLAB demo for one pair of (c, h, w) arrays, with explicit edge lists."""
    c, h, w = feat1.shape
    n = h * w
    x1, x2 = feat1.reshape(c, n).T, feat2.reshape(c, n).T
    z = 0.5 * (x1 + x2)
    z = (z - z.mean(axis=0)) / (z.std(axis=0, ddof=1) + 1e-6)
    idx = np.arange(n).reshape(h, w)
    pairs = np.concatenate([
        np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], axis=1),
        np.stack([idx[:-1, :].ravel(), idx[1:, :].ravel()], axis=1),
        np.stack([idx[:-1, :-1].ravel(), idx[1:, 1:].ravel()], axis=1),
        np.stack([idx[1:, :-1].ravel(), idx[:-1, 1:].ravel()], axis=1),
    ])
    delta2 = ((z[pairs[:, 0]] - z[pairs[:, 1]]) ** 2).sum(axis=1)
    # An odd edge count would make NumPy's median one element; this grid has an even count,
    # where PyTorch takes the lower middle element.
    sigma2 = max(np.sort(delta2)[(len(delta2) - 1) // 2], 1e-6)
    weights = np.exp(-delta2 / (2 * sigma2))
    affinity = np.zeros((n, n))
    affinity[pairs[:, 0], pairs[:, 1]] = weights
    affinity[pairs[:, 1], pairs[:, 0]] = weights
    scale = 1 / np.sqrt(np.maximum(affinity.sum(axis=1), 1e-8))
    laplacian = np.eye(n) - scale[:, None] * affinity * scale[None, :]
    system = np.eye(n) + alpha * laplacian
    return [np.linalg.solve(system, x).T.reshape(c, h, w) for x in (x1, x2)]


class HarmonicSmoothTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.feat1 = torch.rand(2, 5, 6, 7, dtype=torch.float64)
        self.feat2 = torch.rand(2, 5, 6, 7, dtype=torch.float64)

    def test_zero_alpha_returns_the_inputs(self):
        out1, out2 = harmonic_smooth(self.feat1, self.feat2, 0.0)
        self.assertIs(out1, self.feat1)
        self.assertIs(out2, self.feat2)

    def test_matches_the_reference_implementation(self):
        for alpha in (0.5, 8.0):
            out1, out2 = harmonic_smooth(self.feat1, self.feat2, alpha)
            for item in range(2):
                ref1, ref2 = reference_structural(self.feat1[item].numpy(), self.feat2[item].numpy(), alpha)
                np.testing.assert_allclose(out1[item].numpy(), ref1, atol=1e-9)
                np.testing.assert_allclose(out2[item].numpy(), ref2, atol=1e-9)

    def test_laplacian_is_symmetric_with_eight_neighbours(self):
        laplacian = shared_laplacian(self.feat1)
        self.assertTrue(torch.allclose(laplacian, laplacian.transpose(1, 2)))
        # Off-diagonal entries: two per edge (horizontal, vertical and both diagonals of a 6x7 grid).
        self.assertEqual(int((laplacian[0] != 0).sum()) - 6 * 7, 2 * (5 * 7 + 6 * 6 + 2 * 5 * 6))

    def test_smoothing_reduces_variation_and_is_differentiable(self):
        feat1 = self.feat1.clone().requires_grad_()
        out1, out2 = harmonic_smooth(feat1, self.feat2, 2.0)
        self.assertLess(out1.var(dim=(2, 3)).sum().item(), self.feat1.var(dim=(2, 3)).sum().item())
        (out1.sum() + out2.sum()).backward()
        self.assertTrue(torch.isfinite(feat1.grad).all())


class PromptCCIntegrationTests(unittest.TestCase):
    def encoder(self, alpha, h=3, w=4):
        from models_CC import Image_Encoder
        encoder = Image_Encoder.__new__(Image_Encoder)  # only the attributes the smoothing uses
        encoder.h, encoder.w, encoder.harmonic_alpha = h, w, alpha
        return encoder

    def test_patch_sequence_is_smoothed_on_its_row_major_grid(self):
        torch.manual_seed(0)
        feat_A, feat_B = torch.rand(2, 12, 5, dtype=torch.float64), torch.rand(2, 12, 5, dtype=torch.float64)
        out_A, out_B = self.encoder(2.0).harmonic_smooth_patches(feat_A, feat_B)
        # Token i is the patch in row i // w, column i % w.
        grid_A = torch.stack([feat_A[:, i * 4:(i + 1) * 4, :] for i in range(3)], dim=1).permute(0, 3, 1, 2)
        grid_B = torch.stack([feat_B[:, i * 4:(i + 1) * 4, :] for i in range(3)], dim=1).permute(0, 3, 1, 2)
        ref_A, ref_B = harmonic_smooth(grid_A, grid_B, 2.0)
        self.assertTrue(torch.allclose(out_A, ref_A.permute(0, 2, 3, 1).reshape(2, 12, 5)))
        self.assertTrue(torch.allclose(out_B, ref_B.permute(0, 2, 3, 1).reshape(2, 12, 5)))

    def test_zero_alpha_leaves_the_patches_unchanged(self):
        feat_A, feat_B = torch.rand(1, 12, 5), torch.rand(1, 12, 5)
        out_A, out_B = self.encoder(0.0).harmonic_smooth_patches(feat_A, feat_B)
        self.assertIs(out_A, feat_A)
        self.assertIs(out_B, feat_B)

    def test_checkpoints_without_alpha_are_the_baseline(self):
        from checkpoints import MODEL_SETTINGS, complete_settings
        old = {name: None for name in MODEL_SETTINGS if name != 'harmonic_alpha'}
        self.assertEqual(complete_settings(old)['harmonic_alpha'], 0.0)
        self.assertEqual(complete_settings({**old, 'harmonic_alpha': 2.0})['harmonic_alpha'], 2.0)


if __name__ == '__main__':
    unittest.main()
