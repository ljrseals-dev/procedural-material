import unittest
import numpy as np
from marbles_math import generate_material


class GeneratorTests(unittest.TestCase):
    def test_dimensions_and_channels(self):
        maps = generate_material(size=32, seed=7)
        self.assertEqual(maps.albedo.shape, (32, 32, 3))
        self.assertEqual(maps.normal.shape, (32, 32, 3))
        for image in (maps.roughness, maps.height, maps.snow, maps.moss):
            self.assertEqual(image.shape, (32, 32))

    def test_deterministic_seed(self):
        a = generate_material(size=32, seed=99)
        b = generate_material(size=32, seed=99)
        np.testing.assert_array_equal(a.albedo, b.albedo)
        np.testing.assert_array_equal(a.height, b.height)

    def test_seed_divergence(self):
        a = generate_material(size=32, seed=1)
        b = generate_material(size=32, seed=2)
        self.assertFalse(np.array_equal(a.albedo, b.albedo))

    def test_outputs_bounded_and_finite(self):
        maps = generate_material(size=32, seed=11)
        for image in (maps.albedo, maps.normal, maps.roughness,
                      maps.height, maps.snow, maps.moss):
            self.assertTrue(np.all(np.isfinite(image)))
            self.assertGreaterEqual(float(image.min()), 0.0)
            self.assertLessEqual(float(image.max()), 1.0)

    def test_invalid_size_rejected(self):
        with self.assertRaises(ValueError):
            generate_material(size=8)

    def test_invalid_params_rejected(self):
        for kwargs in (
            {"snow_coverage": 1.1},
            {"snow_coverage": -0.1},
            {"snow_opacity": 2.0},
            {"moss_density": -0.5},
            {"normal_strength": 0.0},
        ):
            with self.assertRaises(ValueError):
                generate_material(size=32, **kwargs)

    def test_cross_resolution_snow_consistency(self):
        """Same params at 64 vs 128 -> similar mean snow coverage."""
        a = generate_material(size=64, seed=3, snow_coverage=0.6)
        b = generate_material(size=128, seed=3, snow_coverage=0.6)
        self.assertAlmostEqual(a.snow.mean(), b.snow.mean(), delta=0.10)

    def test_tileable_generator_seam(self):
        maps = generate_material(size=128, seed=5, tileable=True)
        h = maps.height
        lr_edge = float(np.abs(h[:, 0] - h[:, -1]).mean())
        lr_int = float(np.abs(h[:, 1] - h[:, 0]).mean())
        self.assertLessEqual(lr_edge, lr_int * 3.0 + 1e-6)


if __name__ == "__main__":
    unittest.main()
