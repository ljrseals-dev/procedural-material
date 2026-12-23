import tempfile
import unittest
from pathlib import Path
import numpy as np
from marbles_math import generate_material
from marbles_math.families import generate_family
from marbles_math.export import (
    export_maps, write_pgm, write_ppm, write_png, read_pgm, read_ppm, _to_u8,
    export_gltf_material, export_unreal_sidecar,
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

    def test_png_writes_signature(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.png"
            write_png(p, np.zeros((8, 8)))
            self.assertEqual(p.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertGreater(p.stat().st_size, 60)

    def test_png_rejects_bad_shape(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                write_png(Path(d) / "bad.png", np.zeros((8, 8, 4)))

    def test_export_maps_png_includes_metallic_and_ao(self):
        maps = generate_family("metal", size=32, seed=0)
        with tempfile.TemporaryDirectory() as d:
            paths = export_maps(maps, d, fmt="png")
            names = {p.name for p in paths}
            self.assertIn("metallic.png", names)
            self.assertIn("ambient-occlusion.png", names)

    def test_gltf_and_unreal_sidecar(self):
        maps = generate_family("stone", size=32, seed=0)
        with tempfile.TemporaryDirectory() as d:
            gp = export_gltf_material(maps, d, material_name="M_Test")
            up = export_unreal_sidecar(maps, d, material_name="M_Test")
            self.assertTrue(gp.exists())
            self.assertTrue(up.exists())
            self.assertIn("M_Test", up.read_text())


if __name__ == "__main__":
    unittest.main()
