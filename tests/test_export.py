import tempfile
import unittest
from pathlib import Path
import numpy as np
from marbles_math import generate_material
from marbles_math.families import generate_family
from marbles_math.export import (
    export_maps, write_pgm, write_ppm, write_png, read_pgm, read_ppm, read_png,
    _to_u8, pack_orm, export_gltf_material, export_unreal_sidecar,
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

    def test_png_round_trip(self):
        rng = np.random.default_rng(0)
        img = rng.random((16, 16, 3))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.png"
            write_png(p, img)
            back = read_png(p)
        np.testing.assert_array_equal(_to_u8(back), _to_u8(img))

    def test_png_crc_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.png"
            write_png(p, np.zeros((8, 8)))
            raw = bytearray(p.read_bytes())
            raw[29] ^= 0x01
            p.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "CRC"):
                read_png(p)

    def test_png_truncation_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "short.png"
            p.write_bytes(b"\\x89PNG\\r\\n\\x1a\\n" + b"\\x00" * 4)
            with self.assertRaises(ValueError):
                read_png(p)

    def test_png_writes_signature(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.png"
            write_png(p, np.zeros((8, 8)))
            self.assertEqual(p.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_orm_pack_channels(self):
        maps = generate_family("metal", size=16, seed=0)
        orm = pack_orm(maps)
        self.assertEqual(orm.shape, (16, 16, 3))
        np.testing.assert_allclose(orm[..., 1], maps.roughness)
        np.testing.assert_allclose(orm[..., 2], maps.metallic)

    def test_export_maps_png_includes_orm(self):
        maps = generate_family("metal", size=32, seed=0)
        with tempfile.TemporaryDirectory() as d:
            paths = export_maps(maps, d, fmt="png")
            names = {p.name for p in paths}
            self.assertIn("metallic.png", names)
            self.assertIn("ambient-occlusion.png", names)
            self.assertIn("orm.png", names)

    def test_gltf_schema_arrays(self):
        maps = generate_family("stone", size=32, seed=0)
        with tempfile.TemporaryDirectory() as d:
            export_maps(maps, d, fmt="png")
            gp = export_gltf_material(maps, d, material_name="M_Test", fmt="png")
            import json
            doc = json.loads(gp.read_text())
            for k in ("asset", "images", "samplers", "textures", "materials"):
                self.assertIn(k, doc)
            self.assertEqual(doc["asset"]["version"], "2.0")

    def test_unreal_sidecar_hashes(self):
        maps = generate_family("stone", size=32, seed=0)
        with tempfile.TemporaryDirectory() as d:
            export_maps(maps, d, fmt="png")
            up = export_unreal_sidecar(maps, d, material_name="M_Test", fmt="png")
            import json
            doc = json.loads(up.read_text())
            self.assertIn("sha256", doc)
            self.assertIn("BaseColor", doc["sha256"])


if __name__ == "__main__":
    unittest.main()
