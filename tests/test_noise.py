import unittest
import numpy as np
from marbles_math.noise import value_noise, fractal_noise


class NoiseTests(unittest.TestCase):
    def test_value_noise_shape_bounds(self):
        rng = np.random.default_rng(0)
        n = value_noise(64, 8, rng)
        self.assertEqual(n.shape, (64, 64))
        self.assertGreaterEqual(float(n.min()), 0.0)
        self.assertLessEqual(float(n.max()), 1.0)

    def test_value_noise_rejects_bad_args(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            value_noise(1, 8, rng)
        with self.assertRaises(ValueError):
            value_noise(16, 0, rng)

    def test_fractal_noise_deterministic(self):
        a = fractal_noise(32, seed=5)
        b = fractal_noise(32, seed=5)
        np.testing.assert_array_equal(a, b)

    def test_fractal_noise_seed_divergence(self):
        a = fractal_noise(32, seed=5)
        b = fractal_noise(32, seed=6)
        self.assertFalse(np.array_equal(a, b))

    def test_fractal_noise_rejects_bad_args(self):
        with self.assertRaises(ValueError):
            fractal_noise(32, seed=0, octaves=0)
        with self.assertRaises(ValueError):
            fractal_noise(32, seed=0, persistence=1.0)
        with self.assertRaises(ValueError):
            fractal_noise(32, seed=0, base_cells=0)

    def test_tileable_seam(self):
        """Left/right and top/bottom edges should match within one cell."""
        n = fractal_noise(128, seed=3, tileable=True)
        # Compare the first and last columns after a one-pixel shift:
        # a truly tileable field has edge_diff <= interior_diff.
        lr_edge = float(np.abs(n[:, 0] - n[:, -1]).mean())
        lr_interior = float(np.abs(n[:, 1] - n[:, 0]).mean())
        tb_edge = float(np.abs(n[0, :] - n[-1, :]).mean())
        tb_interior = float(np.abs(n[1, :] - n[0, :]).mean())
        self.assertLessEqual(lr_edge, lr_interior * 3.0 + 1e-6)
        self.assertLessEqual(tb_edge, tb_interior * 3.0 + 1e-6)

    def test_non_tileable_not_forced_tileable(self):
        """Sanity: with tileable=False we do NOT expect seam continuity."""
        n = fractal_noise(128, seed=3, tileable=False)
        lr_edge = float(np.abs(n[:, 0] - n[:, -1]).mean())
        self.assertGreater(lr_edge, 0.0)


if __name__ == "__main__":
    unittest.main()
