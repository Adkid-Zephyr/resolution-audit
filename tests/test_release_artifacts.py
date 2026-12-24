import csv
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).parents[1]


class ReleaseArtifactTests(unittest.TestCase):
    def assert_pinned_submissions(self, rows):
        manifest = json.loads((ROOT / "release/inputs.json").read_text())
        prefix = "data/experiments/evaluation/verified/"
        pinned = {
            path.removeprefix(prefix).split("/", 1)[0]
            for path in manifest
            if path.startswith(prefix)
        }
        missing = {row["submission"] for row in rows} - pinned
        self.assertFalse(missing, f"Unpinned Verified submissions: {sorted(missing)}")

    def test_verified_annotations_are_unique_and_complete(self):
        records = json.loads((ROOT / "data/verified_annotations.json").read_text())
        ids = [record["id"] for record in records]
        self.assertEqual(len(ids), 500)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all("difficulty" in record and "created_at" in record for record in records))

    def test_tier_release_has_ranked_unique_submissions(self):
        with (ROOT / "release/tiers_verified_top30.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assert_pinned_submissions(rows)
        self.assertEqual(len(rows), 30)
        self.assertEqual([int(row["leaderboard_rank"]) for row in rows], list(range(1, 31)))
        self.assertEqual(len({row["submission"] for row in rows}), 30)
        self.assertTrue(all(int(row["n"]) == 500 for row in rows))

    def test_factorial_release_schema_and_membership(self):
        with (ROOT / "release/factorial_design.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assert_pinned_submissions(rows)
        self.assertEqual(len(rows), 61)
        self.assertTrue(all(row["scaffold_normalised"] and row["model_normalised"] for row in rows))
        self.assertEqual(len({row["submission"] for row in rows}), len(rows))


if __name__ == "__main__":
    unittest.main()
