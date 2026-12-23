import tempfile
import unittest
from pathlib import Path
from marbles_math.graph import (
    MaterialGraph, GraphNode, evaluate_graph, validate_graph,
    save_graph, load_graph, NODE_REGISTRY, register_node, NodeType,
)
from marbles_math.recipes import MaterialRecipe, evaluate_recipe, save_recipe, load_recipe


class GraphTests(unittest.TestCase):
    def test_legacy_layers_convert(self):
        g = MaterialGraph.from_legacy({
            "name": "stone", "size": 32, "seed": 1,
            "layers": [{"node": "ao", "params": {"radius": 2}}],
        })
        self.assertEqual(validate_graph(g), [])
        maps = evaluate_graph(g)
        self.assertEqual(maps.albedo.shape, (32, 32, 3))
        self.assertIsNotNone(maps.ambient_occlusion)

    def test_cycle_rejected(self):
        g = MaterialGraph(
            family="stone", size=32, seed=1,
            nodes=[
                GraphNode(id="a", type="ao", input_edges={"maps": "b"}),
                GraphNode(id="b", type="ao", input_edges={"maps": "a"}),
            ],
            output_node="a",
        )
        errs = validate_graph(g)
        self.assertTrue(any("cycle" in e for e in errs))

    def test_unknown_node_rejected(self):
        g = MaterialGraph.from_legacy({
            "name": "stone", "size": 32,
            "layers": [{"node": "does_not_exist"}],
        })
        self.assertTrue(validate_graph(g))

    def test_graph_json_round_trip(self):
        g = MaterialGraph.from_legacy({
            "name": "wood", "size": 32, "seed": 5,
            "layers": [{"node": "normal", "params": {"strength": 3.0}}],
        })
        with tempfile.TemporaryDirectory() as d:
            p = save_graph(g, Path(d) / "g.json")
            g2 = load_graph(p)
        self.assertEqual(g.to_dict(), g2.to_dict())

    def test_disconnected_node_rejected(self):
        g = MaterialGraph(nodes=[
            GraphNode(id="src", type="source"),
            GraphNode(id="unused", type="source"),
        ], output_node="src")
        self.assertTrue(any("disconnected from output" in e for e in validate_graph(g)))

    def test_missing_output_node_rejected(self):
        g = MaterialGraph(nodes=[GraphNode(id="s", type="source")])
        self.assertTrue(any("output_node" in e for e in validate_graph(g)))

    def test_unknown_output_node_rejected(self):
        g = MaterialGraph(nodes=[GraphNode(id="s", type="source")], output_node="missing")
        self.assertTrue(any("not in nodes" in e for e in validate_graph(g)))

    def test_output_without_maps_rejected(self):
        name = "m15_node_without_maps"
        register_node(NodeType(name, inputs=(), outputs=("value",), fn=lambda p, c: {"value": 1}))
        g = MaterialGraph(nodes=[GraphNode(id="out", type=name)], output_node="out")
        self.assertTrue(any("expected output 'maps'" in e for e in validate_graph(g)))

    def test_custom_output_maps_contract(self):
        name = "m15_node_with_maps"
        register_node(NodeType(name, inputs=(), outputs=("maps",), fn=lambda p, c: {"maps": object()}))
        g = MaterialGraph(nodes=[GraphNode(id="out", type=name)], output_node="out")
        self.assertEqual(validate_graph(g), [])

    def test_recipe_shim(self):
        r = MaterialRecipe(name="stone", size=32, seed=2,
                           layers=[{"node": "snow", "params": {"coverage": 0.4}}])
        maps = evaluate_recipe(r)
        self.assertEqual(maps.albedo.shape, (32, 32, 3))


if __name__ == "__main__":
    unittest.main()
