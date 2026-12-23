import unittest
import numpy as np
from marbles_math.effects import (
    smoothstep, surface_slope, snow_mask, moss_mask, normal_map, blend,
    calibrate_threshold,
)


class EffectsTests(unittest.TestCase):
    def test_smoothstep_bounds(self):
        x = np.linspace(-1, 2, 64)
        y = smoothstep(0.0, 1.0, x)
        self.assertAlmostEqual(float(y.min()), 0.0)
        self.assertAlmostEqual(float(y.max()), 1.0)

    def test_slope_resolution_independent(self):
        for size in (32, 64, 128):
            ramp = np.tile(np.linspace(0.0, 1.0, size), (size, 1))
            s = surface_slope(ramp)[1:-1, 1:-1]
            self.assertAlmostEqual(float(s.mean()), 1.0, places=1)

    def test_snow_steep_slope_gated_to_zero(self):
        """M5: steep slopes lose snow to true zero when slope_floor=0."""
        h = np.tile(np.linspace(0.0, 1.0, 64), (64, 1))
        m = snow_mask(h, coverage=1.0, slope_floor=0.0)
        # Interior of ramp has slope ~1.0 -> well above slope_limit*2 -> gate 0.
        self.assertLess(float(m[1:-1, 1:-1].mean()), 0.05)

    def test_snow_legacy_slope_floor(self):
        h = np.tile(np.linspace(0.0, 1.0, 64), (64, 1))
        m = snow_mask(h, coverage=1.0, slope_floor=0.35)
        # Legacy 35% baseline retained.
        self.assertGreater(float(m[1:-1, 1:-1].mean()), 0.30)

    def test_snow_coverage_zero_and_one(self):
        h = np.linspace(0, 1, 64).reshape(1, -1).repeat(64, 0)
        self.assertEqual(float(snow_mask(h, coverage=0.0).max()), 0.0)
        flat = np.full((32, 32), 0.5)
        self.assertGreater(float(snow_mask(flat, coverage=1.0).mean()), 0.99)

    def test_periodic_normal_map_seam(self):
        """M5: periodic normal map has no seam."""
        h = np.random.default_rng(0).random((64, 64))
        nm = normal_map(h, periodic=True)
        seam = float(np.abs(nm[:, 0, 0] - nm[:, -1, 0]).mean())
        interior = float(np.abs(nm[:, 1, 0] - nm[:, 0, 0]).mean())
        self.assertLessEqual(seam, interior * 4.0 + 1e-6)

    def test_non_periodic_normal_map_has_seam(self):
        h = np.random.default_rng(0).random((64, 64))
        nm = normal_map(h, periodic=False)
        seam = float(np.abs(nm[:, 0, 0] - nm[:, -1, 0]).mean())
        interior = float(np.abs(nm[:, 1, 0] - nm[:, 0, 0]).mean())
        # Non-periodic gradient uses edge differences -> seam is typically larger.
        self.assertGreater(seam, interior * 0.5)

    def test_calibrate_threshold_inverts_coverage(self):
        field = np.linspace(0.0, 1.0, 1000)
        t = calibrate_threshold(field, 0.25)
        # 25% above threshold -> threshold around 0.75.
        self.assertAlmostEqual(t, 0.75, places=2)


if __name__ == "__main__":
    unittest.main()
