import unittest
import numpy as np
from marbles_math import generate_material
from marbles_math.metrics import (
    histogram_distance, structure_distance, radial_energy,
    material_diversity_report, calibration_report,
)


class MetricsTests(unittest.TestCase):
    def test_histogram_distance_identical_is_zero(self):
        a = np.linspace(0, 1, 256).reshape(16, 16)
        self.assertAlmostEqual(histogram_distance(a, a), 0.0, places=6)

    def test_histogram_distance_bounded(self):
        a = np.zeros((16, 16))
        b = np.ones((16, 16))
        d = histogram_distance(a, b)
        self.assertGreaterEqual(d, 0.0)
        self.assertLessEqual(d, 2.0)

    def test_structure_distance_identical_is_zero(self):
        a = np.random.default_rng(0).random((32, 32))
        self.assertAlmostEqual(structure_distance(a, a), 0.0, places=6)

    def test_structure_distance_shape_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            structure_distance(np.zeros((16, 16)), np.zeros((32, 32)))

    def test_radial_energy_sums_to_one(self):
        a = np.random.default_rng(0).random((64, 64))
        e = radial_energy(a, bins=32)
        self.assertAlmostEqual(float(e.sum()), 1.0, places=5)

    def test_radial_energy_rejects_non_2d(self):
        with self.assertRaises(ValueError):
            radial_energy(np.zeros((8, 8, 3)))

    def test_diversity_report_deterministic(self):
        batch = [generate_material(size=32, seed=i) for i in range(4)]
        r1 = material_diversity_report(batch)
        r2 = material_diversity_report(batch)
        self.assertEqual(r1, r2)
        self.assertEqual(r1["pairs"], 6)

    def test_diversity_report_requires_two(self):
        r = material_diversity_report([generate_material(size=32, seed=0)])
        self.assertEqual(r["pairs"], 0)

    def test_calibration_report_keys(self):
        maps = generate_material(size=32, seed=0,
                                 snow_coverage=0.6, moss_density=0.4)
        rep = calibration_report(maps, target_snow=0.6, target_moss=0.4)
        for k in ("snow_coverage", "moss_coverage", "height_mean",
                  "height_std", "albedo_mean", "snow_error", "moss_error"):
            self.assertIn(k, rep)
        self.assertEqual(len(rep["albedo_mean"]), 3)


if __name__ == "__main__":
    unittest.main()
