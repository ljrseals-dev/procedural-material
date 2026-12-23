import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class CliTests(unittest.TestCase):
    def _run(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "marbles_math.cli", *args],
            capture_output=True, text=True, check=False,
        )

    def test_family_flag(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._run("--family", "wood", "--size", "32",
                          "--out", d, "--format", "png")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((Path(d) / "albedo.png").exists())

    def test_gltf_and_unreal_flags(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._run("--family", "metal", "--size", "32",
                          "--out", d, "--format", "png",
                          "--gltf", "--unreal")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((Path(d) / "material.gltf").exists())
            self.assertTrue((Path(d) / "M_metal.json").exists())

    def test_report_flag(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._run("--family", "stone", "--size", "32",
                          "--out", d, "--report",
                          "--snow-coverage", "0.4", "--moss-density", "0.3")
            self.assertEqual(r.returncode, 0, r.stderr)
            rep = json.loads((Path(d) / "calibration.json").read_text())
            self.assertIn("snow_error", rep)

    def test_batch_flag(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._run("--family", "stone", "--size", "32",
                          "--out", d, "--batch", "3")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue((Path(d) / "diversity.json").exists())

    def test_invalid_coverage_rejected(self):
        r = self._run("--snow-coverage", "1.5")
        self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
