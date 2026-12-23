import tempfile
import unittest
from pathlib import Path
from marbles_math.recipes import (
    MaterialRecipe, evaluate_recipe, save_recipe, load_recipe,
    RECIPE_NODES, register_node,
)


class RecipeTests(unittest.TestCase):
    def test_recipe_round_trip(self):
        r = MaterialRecipe(name="stone", size=32, seed=5,
                           params={"snow_coverage": 0.3},
                           layers=[{"node": "ao", "params": {"radius": 2}}])
        with tempfile.TemporaryDirectory() as d:
            p = save_recipe(r, Path(d) / "r.json")
            r2 = load_recipe(p)
        self.assertEqual(r, r2)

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

    def test_unknown_recipe_field_rejected(self):
        import json
        with self.assertRaises(ValueError):
            MaterialRecipe.from_json(json.dumps({"unknown_key": 1}))

    def test_duplicate_node_registration_rejected(self):
        with self.assertRaises(ValueError):
            register_node("ao", lambda *a, **k: None)


if __name__ == "__main__":
    unittest.main()
