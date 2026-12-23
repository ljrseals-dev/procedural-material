import unittest
import numpy as np
from marbles_math.families import FAMILIES, generate_family


class FamilyTests(unittest.TestCase):
    def test_all_families_produce_valid_maps(self):
        for name in FAMILIES:
            maps = generate_family(name, size=32, seed=1)
            self.assertEqual(maps.albedo.shape, (32, 32, 3), name)
            self.assertEqual(maps.normal.shape, (32, 32, 3), name)
            self.assertIsNotNone(maps.metallic, name)
            self.assertIsNotNone(maps.ambient_occlusion, name)
            for im in (maps.albedo, maps.normal, maps.roughness,
                       maps.height, maps.snow, maps.moss,
                       maps.metallic, maps.ambient_occlusion):
                self.assertTrue(np.all(np.isfinite(im)), name)
                self.assertGreaterEqual(float(im.min()), 0.0, name)
                self.assertLessEqual(float(im.max()), 1.0, name)

    def test_metal_is_metallic(self):
        m = generate_family("metal", size=32, seed=1)
        self.assertGreater(float(m.metallic.mean()), 0.9)

    def test_fabric_is_not_metallic(self):
        m = generate_family("fabric", size=32, seed=1)
        self.assertEqual(float(m.metallic.max()), 0.0)

    def test_families_are_diverse(self):
        """At least two distinct albedos across families."""
        albedos = [generate_family(n, size=32, seed=1).albedo
                   for n in FAMILIES]
        for i in range(len(albedos)):
            for j in range(i + 1, len(albedos)):
                diff = float(np.abs(albedos[i] - albedos[j]).mean())
                self.assertGreater(diff, 0.01)

    def test_unknown_family_rejected(self):
        with self.assertRaises(ValueError):
            generate_family("unobtainium", size=32)


if __name__ == "__main__":
    unittest.main()
