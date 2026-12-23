import tempfile
import unittest
from pathlib import Path
from marbles_math.recipes import (
    MaterialRecipe, evaluate_recipe, save_recipe, load_recipe,
)
from marbles_math.graph import NODE_REGISTRY, register_node, NodeType


class RecipeTests(unittest.TestCase):
    def test_recipe_round_trip(self):
        r = MaterialRecipe(name="stone", size=32, seed=5,
                           params={"snow_coverage": 0.3},
                           layers=[{"node": "ao", "params": {"radius": 2}}])
        with tempfile.TemporaryDirectory() as d:
            p = save_recipe(r, Path(d) / "r.json")
            r2 = load_recipe(p)
        self.assertEqual(r.name, r2.name)
        self.assertEqual(r.size, r2.size)

    def test_recipe_evaluation(self):
        r = MaterialRecipe(name="stone", size=32, seed=5,
                           layers=[
                               {"node": "snow", "params": {"coverage": 0.5, "opacity": 0.9}},
                               {"node": "ao", "params": {"radius": 2}},
                           ])
        maps = evaluate_recipe(r)
        self.assertEqual(maps.albedo.shape, (32, 32, 3))
        self.assertIsNotNone(maps.ambient_occlusion)

    def test_unknown_node_rejected(self):
        r = MaterialRecipe(name="stone", size=32,
                           layers=[{"node": "does_not_exist"}])
        with self.assertRaises(ValueError):
            evaluate_recipe(r)


if __name__ == "__main__":
    unittest.main()
