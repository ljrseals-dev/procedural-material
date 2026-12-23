import tempfile
import unittest
from pathlib import Path
from marbles_math.families import generate_family
from marbles_math.renderer import render_previews


class M15RendererTests(unittest.TestCase):
    def test_renderer_writes_sphere_plane_and_report(self):
        maps = generate_family("stone", size=32, seed=9)
        with tempfile.TemporaryDirectory() as d:
            report = render_previews(maps, d, "stone", size=64)
            self.assertTrue((Path(d) / report["previews"]["sphere"]).is_file())
            self.assertTrue((Path(d) / report["previews"]["plane"]).is_file())
            self.assertTrue((Path(d) / report["report"]).is_file())


if __name__ == "__main__":
    unittest.main()
