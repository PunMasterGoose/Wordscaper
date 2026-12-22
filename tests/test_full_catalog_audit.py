"""Regression checks for the full 1–5000 word-only catalog audit."""
import csv
import json
import unittest
from pathlib import Path

from scripts.reconcile_answer_bank import audit_and_reconcile, word_set, check_wheel

ROOT = Path(__file__).resolve().parents[1]


class FullCatalogAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = json.loads((ROOT / "data/wordscapes_answers.json").read_text())
        cls.rows = {r[0]: r for r in cls.payload["catalog"]}
        cls.live = {r["level"]: r for r in cls.payload["puzzles"]}
        with (ROOT / "docs/catalog_audit_full_2026-12-21.csv").open(
            encoding="utf-8", newline=""
        ) as stream:
            cls.report = list(csv.DictReader(stream))

    def test_all_level_ids_and_audit_records(self):
        expected = set(range(1, 5001))
        self.assertEqual(set(self.rows) | set(self.live), expected)
        self.assertFalse(set(self.rows) & set(self.live))
        self.assertEqual([int(r["level"]) for r in self.report], list(range(1, 5001)))
        _, audit = audit_and_reconcile(self.payload, {}, {}, 1, 5000)
        self.assertTrue(all(r["status"] != "missing_level" for r in audit))

    def test_every_logged_change_is_present_and_wheel_legal(self):
        for entry in self.report:
            level = int(entry["level"])
            row = self.rows.get(level)
            wheel = row[2] if row else self.live[level]["wheel"]
            words = word_set(row[4] if row else self.live[level]["answers"])
            check_wheel(wheel, words)
            self.assertEqual(wheel, entry["wheel"], level)
            # Count is historical when the catalog is later extended; this
            # audit is a minimum completeness regression for audited words.
            self.assertGreaterEqual(len(words), int(entry["new_count"]), level)
            additions = set(filter(None, entry["added"].split(";")))
            removals = set(filter(None, entry["removed"].split(";")))
            self.assertTrue(additions <= words, level)
            self.assertFalse(removals & words, level)
            if additions or removals:
                self.assertGreaterEqual(len(set(entry["source_hosts"].split(";"))), 3, level)
            if removals:
                self.assertEqual((level, removals), (4490, {"HICK"}))

    def test_regression_examples(self):
        expected = {193: {"IMPOSE"}, 194: {"LOCAL", "LOCALE"},
                    241: {"EJECT", "REJECT"}, 2004: {"NETHER", "THERE"},
                    2063: {"LICE", "RECOIL"}, 4490: {"KITE"},
                    5000: {"RHINO", "CHRONIC"}}
        for level, words in expected.items():
            self.assertTrue(words <= word_set(self.rows[level][4]), level)
        self.assertNotIn("HICK", word_set(self.rows[4490][4]))
        self.assertEqual(self.live[17]["wheel"], "INPRT")
        # This board has seven wheel letters but only shorter required
        # answers; the seven-letter anagram is a bonus, not a required answer.
        self.assertEqual(self.rows[4084][2], "AAEGRTT")
        self.assertNotIn("REGATTA", word_set(self.rows[4084][4]))


if __name__ == "__main__":
    unittest.main()
