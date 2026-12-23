import unittest
from marbles_math.graph import MaterialGraph, GraphNode
from marbles_math.graph_batch import generate_graph_batch
from marbles_math.metrics import hash_material


class GraphBatchTests(unittest.TestCase):
    def _graph(self):
        return MaterialGraph(family="stone", size=32, seed=3, tileable=True,
            nodes=[GraphNode(id="src", type="source"),
                   GraphNode(id="normal", type="normal", params={"strength": 2.0},
                             input_edges={"maps": "src"})],
            output_node="normal")

    def test_seed_reproducibility_and_original_immutability(self):
        graph = self._graph()
        before = graph.to_dict()
        first = generate_graph_batch(graph, 2, 20)
        second = generate_graph_batch(graph, 2, 20)
        self.assertEqual(graph.to_dict(), before)
        self.assertEqual([x["seed"] for x in first], [20, 21])
        self.assertEqual([hash_material(x["maps"]) for x in first],
                         [hash_material(x["maps"]) for x in second])
        self.assertTrue(all(x["validation"]["status"] == "PASS" for x in first))
        self.assertNotEqual(hash_material(first[0]["maps"]), hash_material(first[1]["maps"]))

    def test_graph_parameters_are_evaluated(self):
        a = self._graph()
        b = self._graph()
        b.nodes[1].params["strength"] = 8.0
        ma = generate_graph_batch(a, 1, 9)[0]["maps"]
        mb = generate_graph_batch(b, 1, 9)[0]["maps"]
        self.assertNotEqual(hash_material(ma), hash_material(mb))


if __name__ == "__main__":
    unittest.main()
