import unittest
import numpy as np
from marbles_math.families import FAMILIES, generate_family
from marbles_math.validation import periodicity_report, validate_material


class M15ValidationTests(unittest.TestCase):
    def test_periodicity_detects_nonmatching_edges(self):
        a = np.zeros((8, 8), dtype=float)
        a[:, -1] = 1.0
        self.assertEqual(periodicity_report(a)["status"], "FAIL")

    def test_periodic_noise_boundary(self):
        from marbles_math.noise import fractal_noise
        a = fractal_noise(128, 7, tileable=True)
        report = periodicity_report(a)
        self.assertEqual(report["status"], "PASS", report)

    def test_all_families_have_numeric_reports(self):
        for family in FAMILIES:
            maps = generate_family(family, size=128, seed=42, tileable=True)
            report = validate_material(maps, periodic=True, family=family, seed=3)
            self.assertEqual(report["status"], "PASS", {family: report["hard_failures"], "maps": {k: v.get("periodicity") for k, v in report["maps"].items()}})
            self.assertEqual(set(report["maps"]), set(maps.all_fields()))


if __name__ == "__main__":
    unittest.main()
