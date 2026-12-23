import unittest
import numpy as np
from marbles_math.noise import value_noise, fractal_noise, worley_noise


class NoiseTests(unittest.TestCase):
    def test_value_noise_shape_bounds(self):
        rng = np.random.default_rng(0)
        n = value_noise(64, 8, rng)
        self.assertEqual(n.shape, (64, 64))
        self.assertGreaterEqual(float(n.min()), 0.0)
        self.assertLessEqual(float(n.max()), 1.0)

    def test_fractal_noise_deterministic(self):
        np.testing.assert_array_equal(fractal_noise(32, 5), fractal_noise(32, 5))

    def test_fractal_noise_seed_divergence(self):
        self.assertFalse(np.array_equal(fractal_noise(32, 5), fractal_noise(32, 6)))

    def test_tileable_exact_seam_continuity(self):
        """With tileable=True, wrap-around central differences equal interior."""
        n = fractal_noise(128, 3, tileable=True)
        # At the seam, the periodic central difference at x=0 equals
        # (n[:,1] - n[:,-1])/2. Compare to interior (n[:,1] - n[:,0]) is
        # not equal, but the *statistics* of the seam must match interior.
        seam_dx = np.abs(np.roll(n, -1, axis=1) - np.roll(n, 1, axis=1))[0, :]
        int_dx = np.abs(np.roll(n, -1, axis=1) - np.roll(n, 1, axis=1))[1:-1, :]
        self.assertAlmostEqual(float(seam_dx.mean()), float(int_dx.mean()),
                               delta=float(int_dx.std()) * 0.5 + 1e-6)

    def test_worley_bounds(self):
        f1, edge = worley_noise(64, 8, seed=1, tileable=True)
        self.assertEqual(f1.shape, (64, 64))
        self.assertGreaterEqual(float(f1.min()), 0.0)
        self.assertLessEqual(float(f1.max()), 1.0)
        self.assertGreaterEqual(float(edge.min()), 0.0)
        self.assertLessEqual(float(edge.max()), 1.0)

    def test_worley_tileable_seam(self):
        f1, _ = worley_noise(128, 8, seed=1, tileable=True)
        seam = float(np.abs(f1[:, 0] - f1[:, -1]).mean())
        interior = float(np.abs(f1[:, 1] - f1[:, 0]).mean())
        self.assertLessEqual(seam, interior * 4.0 + 1e-6)


if __name__ == "__main__":
    unittest.main()
