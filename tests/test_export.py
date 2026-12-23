import tempfile
import unittest
from pathlib import Path
import numpy as np
from marbles_math import generate_material
from marbles_math.export import (
    export_maps, write_pgm, write_ppm, read_pgm, read_ppm, _to_u8,
)


class ExportTests(unittest.TestCase):
    def test_pgm_round_trip(self):
        rng = np.random.default_rng(0)
        img = rng.random((16, 16))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.pgm"
            write_pgm(p, img)
            back = read_pgm(p)
        np.testing.assert_array_equal(_to_u8(back), _to_u8(img))

    def test_ppm_round_trip(self):
        rng = np.random.default_rng(0)
        img = rng.random((16, 16, 3))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.ppm"
            write_ppm(p, img)
            back = read_ppm(p)
        np.testing.assert_array_equal(_to_u8(back), _to_u8(img))

    def test_ppm_rejects_wrong_channels(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                write_ppm(Path(d) / "bad.ppm", np.zeros((8, 8, 4)))

    def test_export_maps_writes_all_six(self):
        maps = generate_material(size=32, seed=0)
        with tempfile.TemporaryDirectory() as d:
            paths = export_maps(maps, d)
            names = sorted(p.name for p in paths)
            self.assertEqual(names, sorted([
                "albedo.ppm", "normal.ppm", "roughness.pgm",
                "height.pgm", "snow-mask.pgm", "moss-mask.pgm",
            ]))
            for p in paths:
                self.assertTrue(p.exists())


if __name__ == "__main__":
    unittest.main()
