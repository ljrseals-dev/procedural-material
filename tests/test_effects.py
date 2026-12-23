import unittest
import numpy as np
from marbles_math.effects import (
    smoothstep, surface_slope, snow_mask, moss_mask, normal_map, blend,
)


class EffectsTests(unittest.TestCase):
    def test_smoothstep_bounds(self):
        x = np.linspace(-1, 2, 64)
        y = smoothstep(0.0, 1.0, x)
        self.assertAlmostEqual(float(y.min()), 0.0)
        self.assertAlmostEqual(float(y.max()), 1.0)
        with self.assertRaises(ValueError):
            smoothstep(0.5, 0.5, x)

    def test_slope_resolution_independent(self):
        """A unit ramp across the image has slope ~= 1 at any size."""
        for size in (32, 64, 128):
            ramp = np.tile(np.linspace(0.0, 1.0, size), (size, 1))
            slope = surface_slope(ramp)
            # Interior slope should be ~1.0 (edge effects on y ignored).
            interior = slope[1:-1, 1:-1]
            self.assertAlmostEqual(float(interior.mean()), 1.0, places=1)

    def test_slope_constant_field_zero(self):
        z = np.zeros((32, 32))
        self.assertAlmostEqual(float(surface_slope(z).max()), 0.0)

    def test_snow_coverage_zero(self):
        h = np.linspace(0, 1, 64).reshape(1, -1).repeat(64, 0)
        m = snow_mask(h, coverage=0.0)
        self.assertEqual(float(m.max()), 0.0)

    def test_snow_coverage_one(self):
        h = np.full((32, 32), 0.5)
        m = snow_mask(h, coverage=1.0)
        self.assertGreater(float(m.mean()), 0.99)

    def test_snow_coverage_monotonic(self):
        rng = np.random.default_rng(0)
        h = rng.random((64, 64))
        means = [snow_mask(h, coverage=c).mean() for c in (0.2, 0.5, 0.8)]
        self.assertLess(means[0], means[1])
        self.assertLess(means[1], means[2])

    def test_moss_density_zero_and_one(self):
        h = np.full((32, 32), 0.5)
        n = np.full((32, 32), 0.5)
        self.assertEqual(float(moss_mask(h, n, density=0.0).max()), 0.0)
        self.assertGreater(float(moss_mask(h, n, density=1.0).mean()), 0.5)

    def test_normal_map_flat_is_up(self):
        z = np.zeros((32, 32))
        nm = normal_map(z)
        # Encoded (0.5, 0.5, 1.0) -> [0.5, 0.5, 1.0]
        self.assertTrue(np.allclose(nm[..., 0], 0.5))
        self.assertTrue(np.allclose(nm[..., 1], 0.5))
        self.assertTrue(np.allclose(nm[..., 2], 1.0))

    def test_normal_map_resolution_independent(self):
        """A unit ramp gives similar normal tilt at any size."""
        tilts = []
        for size in (64, 128, 256):
            ramp = np.tile(np.linspace(0.0, 1.0, size), (size, 1))
            nm = normal_map(ramp, strength=2.0)
            tilts.append(float(nm[1:-1, 1:-1, 0].mean()))
        self.assertAlmostEqual(tilts[0], tilts[1], places=2)
        self.assertAlmostEqual(tilts[1], tilts[2], places=2)

    def test_normal_map_rejects_bad_strength(self):
        z = np.zeros((8, 8))
        with self.assertRaises(ValueError):
            normal_map(z, strength=0.0)
        with self.assertRaises(ValueError):
            normal_map(z, strength=-1.0)

    def test_blend_2d_and_3d(self):
        a = np.zeros((8, 8))
        b = np.ones((8, 8))
        m = np.full((8, 8), 0.5)
        self.assertTrue(np.allclose(blend(a, b, m), 0.5))

        a3 = np.zeros((8, 8, 3))
        b3 = np.ones((8, 8, 3))
        self.assertTrue(np.allclose(blend(a3, b3, m), 0.5))


if __name__ == "__main__":
    unittest.main()
