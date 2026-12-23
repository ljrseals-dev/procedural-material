import unittest
import numpy as np
from marbles_math import generate_material
from marbles_math.families import generate_family, FAMILIES
from marbles_math.metrics import (
    histogram_distance, structure_distance, radial_energy,
    material_diversity_report, calibration_report, hash_material,
    generate_batch,
)


class MetricsTests(unittest.TestCase):
    def test_histogram_distance_identical_is_zero(self):
        a = np.linspace(0, 1, 256).reshape(16, 16)
        self.assertAlmostEqual(histogram_distance(a, a), 0.0, places=6)

    def test_structure_distance_identical_is_zero(self):
        a = np.random.default_rng(0).random((32, 32))
        self.assertAlmostEqual(structure_distance(a, a), 0.0, places=6)

    def test_radial_energy_sums_to_one(self):
        a = np.random.default_rng(0).random((64, 64))
        e = radial_energy(a, bins=32)
        self.assertAlmostEqual(float(e.sum()), 1.0, places=5)

    def test_hash_is_deterministic(self):
        a = generate_material(size=32, seed=7)
        b = generate_material(size=32, seed=7)
        self.assertEqual(hash_material(a), hash_material(b))

    def test_hash_diverges_across_seeds(self):
        a = generate_material(size=32, seed=7)
        b = generate_material(size=32, seed=8)
        self.assertNotEqual(hash_material(a), hash_material(b))

    def test_batch_deterministic(self):
        b1 = generate_batch("stone", 3, size=32, batch_seed=10)
        b2 = generate_batch("stone", 3, size=32, batch_seed=10)
        for (s1, m1), (s2, m2) in zip(b1, b2):
            self.assertEqual(s1, s2)
            self.assertEqual(hash_material(m1), hash_material(m2))

    def test_batch_rejects_unknown_family(self):
        with self.assertRaises(ValueError):
            generate_batch("unobtainium", 2, size=32)

    def test_diversity_report_shape(self):
        batch = [generate_material(size=32, seed=i) for i in range(4)]
        r = material_diversity_report(batch)
        self.assertEqual(r["pairs"], 6)
        for k in ("histogram", "structure", "radial", "coverage_spread"):
            self.assertIn(k, r)

    def test_calibration_report_reports_signed_error(self):
        maps = generate_material(size=32, seed=0, snow_coverage=0.6)
        rep = calibration_report(maps, target_snow=0.6)
        self.assertIn("snow_target", rep)
        self.assertIn("snow_error", rep)
        # Error is signed, not guaranteed small; both keys exist.
        self.assertEqual(rep["snow_target"], 0.6)


if __name__ == "__main__":
    unittest.main()
