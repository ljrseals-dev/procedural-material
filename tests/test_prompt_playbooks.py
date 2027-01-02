import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "prompts" / "procedural_material_playbooks.json"
FIXTURES_PATH = ROOT / "prompts" / "procedural_material_evaluation_fixtures.json"
SUPPORTED_FAMILIES = {"stone", "wood", "metal", "ceramic", "leather", "fabric", "snow", "moss"}
SUPPORTED_NODES = {"source", "snow", "moss", "normal", "ao"}
REQUIRED_PLAYBOOK_FIELDS = {
    "id", "title", "category", "family", "task", "supported_families",
    "supported_graph_nodes", "inputs", "invariants", "acceptance_checks",
    "output_contract", "safety",
}


class PromptPlaybookProTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        cls.fixtures = json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))

    def test_catalog_schema_and_count(self):
        self.assertEqual(self.catalog["schema"], "marbles-math.prompt-playbook-pro.v1")
        playbooks = self.catalog["playbooks"]
        self.assertEqual(len(playbooks), 25)
        ids = [item["id"] for item in playbooks]
        self.assertEqual(len(ids), len(set(ids)))
        for item in playbooks:
            self.assertTrue(REQUIRED_PLAYBOOK_FIELDS.issubset(item))
            self.assertTrue(item["title"].strip())
            self.assertTrue(item["task"].strip())

    def test_supported_capabilities_match_repository_contract(self):
        for item in self.catalog["playbooks"]:
            self.assertTrue(set(item["supported_families"]).issubset(SUPPORTED_FAMILIES))
            self.assertTrue(set(item["supported_graph_nodes"]).issubset(SUPPORTED_NODES))
            if item["category"] == "surface":
                self.assertIn(item["family"], SUPPORTED_FAMILIES)
            if item["category"] == "graph":
                self.assertTrue(item["supported_graph_nodes"])

    def test_all_families_have_surface_playbooks(self):
        covered = {
            item["family"] for item in self.catalog["playbooks"]
            if item["category"] == "surface"
        }
        self.assertEqual(covered, SUPPORTED_FAMILIES)

    def test_fixture_schema_and_count(self):
        self.assertEqual(self.fixtures["schema"], "marbles-math.prompt-playbook-evaluations.v1")
        fixtures = self.fixtures["fixtures"]
        self.assertEqual(self.fixtures["fixture_count"], 27)
        self.assertEqual(len(fixtures), 27)
        ids = [item["id"] for item in fixtures]
        self.assertEqual(len(ids), len(set(ids)))
        playbook_ids = {item["id"] for item in self.catalog["playbooks"]}
        for fixture in fixtures:
            self.assertIn(fixture["playbook_id"], playbook_ids)
            self.assertTrue(fixture["input"])
            self.assertTrue(fixture["expected"])

    def test_every_playbook_has_fixture_coverage(self):
        covered = {item["playbook_id"] for item in self.fixtures["fixtures"]}
        expected = {item["id"] for item in self.catalog["playbooks"]}
        self.assertEqual(covered, expected)

    def test_prompt_safety_boundaries_are_present(self):
        required_phrases = ("user-supplied prompt text", "Do not execute arbitrary code",
                            "Do not overwrite existing assets")
        for item in self.catalog["playbooks"]:
            joined = " ".join(item["safety"])
            for phrase in required_phrases:
                self.assertIn(phrase, joined)

    def test_regression_fixtures_cover_tileability_and_graph_outputs(self):
        by_id = {item["id"]: item for item in self.fixtures["fixtures"]}
        self.assertIn("boundary_derivatives", by_id["case.26"]["expected"]["required_checks"])
        self.assertEqual(by_id["case.27"]["expected"]["required_output"], "maps")


if __name__ == "__main__":
    unittest.main()
