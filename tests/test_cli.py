import json
import subprocess
import sys
import tempfile
import unittest
from marbles_math.graph import MaterialGraph, GraphNode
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

    def test_validate_render_and_gltf(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._run("--family", "stone", "--size", "32", "--out", d,
                          "--validate", "--render", "--gltf", "--validate-gltf")
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            self.assertTrue((Path(d) / "material-validation.json").exists())
            self.assertTrue((Path(d) / "M_stone-sphere.png").exists())
            self.assertTrue((Path(d) / "M_stone-plane.png").exists())
            self.assertTrue((Path(d) / "gltf-validation.json").exists())
            report = json.loads((Path(d) / "material-validation.json").read_text())
            self.assertEqual(report["export_validation"]["status"], "PASS")
            self.assertEqual(report["renderer_configuration"]["status"], "PASS")
            self.assertIn("sphere", report["preview_files"])

    def test_validate_graph_without_recipe_rejected(self):
        r = self._run("--validate-graph")
        self.assertNotEqual(r.returncode, 0)

    def test_graph_batch_cli(self):
        with tempfile.TemporaryDirectory() as d:
            recipe = Path(d) / "graph.json"
            graph = MaterialGraph(
                family="stone", size=32, seed=5, tileable=True,
                nodes=[GraphNode(id="source", type="source"),
                       GraphNode(id="normal", type="normal", params={"strength": 2.0},
                                 input_edges={"maps": "source"})],
                output_node="normal")
            recipe.write_text(graph.to_json())
            out = Path(d) / "out"
            r = self._run("--recipe", str(recipe), "--validate-graph", "--batch", "2",
                          "--seed", "12", "--out", str(out))
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            self.assertTrue((out / "graph-validation.json").exists())
            self.assertTrue((out / "graph-batch.json").exists())
            self.assertTrue((out / "graph-batch" / "sample-0000-seed-12" / "sample-metadata.json").exists())

    def test_reference_scenes_flag(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._run("--family", "stone", "--size", "16", "--out", d, "--reference-scenes")
            self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
            self.assertTrue((Path(d) / "reference-scenes" / "stone" / "stone-sphere.png").exists())
            self.assertTrue((Path(d) / "reference-scenes" / "fabric" / "fabric-plane.png").exists())

    def test_invalid_coverage_rejected(self):
        r = self._run("--snow-coverage", "1.5")
        self.assertNotEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
