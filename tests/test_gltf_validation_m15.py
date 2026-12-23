import tempfile
import unittest
from pathlib import Path
from marbles_math.families import generate_family
from marbles_math.export import export_maps, export_gltf_material
from marbles_math.gltf_validation import validate_gltf


class M15GltfTests(unittest.TestCase):
    def test_export_structure_and_files(self):
        with tempfile.TemporaryDirectory() as d:
            maps = generate_family("metal", size=32, seed=1)
            export_maps(maps, d, "png")
            p = export_gltf_material(maps, d, "M_Test", "png")
            report = validate_gltf(p)
            self.assertEqual(report["status"], "PASS", report)


if __name__ == "__main__":
    unittest.main()
