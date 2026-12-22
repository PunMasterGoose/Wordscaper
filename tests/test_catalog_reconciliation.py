from collections import Counter
from pathlib import Path
import json
import tempfile
import unittest

from scripts.reconcile_answer_bank import audit_and_reconcile, load_references, source_host


def small_catalog():
    return {
        "puzzles": [{"level": 2, "wheel": "AET", "answers": ["EAT"]}],
        "catalog": [[1, "Test 1", "AEST", 3, "EAT"]],
    }


def consensus(*words):
    return {host: frozenset(words) for host in ("a.example", "b.example", "c.example")}


class CatalogReconciliationTests(unittest.TestCase):
    def test_three_sources_add_words_and_invalidate_old_count(self):
        payload = small_catalog()
        updated, audit = audit_and_reconcile(
            payload, {1: consensus("EAT", "SEAT")}, {}, 1, 2)
        self.assertEqual(updated["catalog"][0], [1,"Test 1","AEST",None,"EAT SEAT"])
        self.assertEqual(updated["puzzles"], payload["puzzles"])
        self.assertEqual(payload["catalog"][0][3:], [3,"EAT"])
        self.assertEqual(audit[0]["status"], "repaired_three_sources")
        self.assertEqual(audit[0]["added_words"], ["SEAT"])
        again, audit2 = audit_and_reconcile(updated, {1: consensus("EAT", "SEAT")}, {}, 1, 2)
        self.assertEqual(again, updated)
        self.assertEqual(audit2[0]["status"], "three_sources_agree")

    def test_ambiguous_or_invalid_references_do_not_change_catalog(self):
        for sources, reason in [
            ({"a.example": frozenset({"EAT","SEAT"})}, "fewer_than_three_distinct_sources"),
            ({"a.example": frozenset({"EAT","SEAT"}),
              "b.example": frozenset({"EAT","TEAS"}),
              "c.example": frozenset({"EAT","SEAT"})}, "reference_disagreement"),
            (consensus("EAT","EATS","SEES"), "reference_wheel_mismatch"),
            (consensus("SEAT"), "would_remove_existing_word"),
        ]:
            with self.subTest(reason=reason):
                payload = small_catalog()
                updated, audit = audit_and_reconcile(payload, {1:sources}, {}, 1, 2)
                self.assertEqual(updated, payload)
                self.assertEqual(audit[0]["status"], "review_required")
                self.assertEqual(audit[0]["reason"], reason)

    def test_hand_verified_rows_are_not_modified_and_counts_do_not_invent_answers(self):
        payload = small_catalog()
        updated, audit = audit_and_reconcile(
            payload, {2: consensus("EAT","TEA")},
            {1:(4, Counter({3:1,4:1})), 2:(4, Counter({4:1}))}, 1, 2)
        self.assertEqual(updated, payload)
        self.assertEqual(audit[0]["metrics"], "possible_count_deficit")
        self.assertEqual(audit[1]["metrics"], "different_wheel_size")
        self.assertEqual(audit[1]["reason"], "hand_verified_entry_requires_review")

    def test_duplicate_host_is_not_an_independent_witness(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "references.json"
            p.write_text(json.dumps({"source":"https://www.example.org/page",
                "entries":[{"level":1,"answers":["EAT"]},
                           {"level":1,"source":"example.org","answers":["EAT"]}]}))
            self.assertEqual(source_host("https://www.example.org/foo"), "example.org")
            self.assertEqual(len(load_references([p])[1]), 1)

    def test_repaired_dusk_and_next_packs(self):
        payload = json.loads(Path("data/wordscapes_answers.json").read_text())
        rows={r[0]:r for r in payload["catalog"]}
        self.assertIn("IMPOSE", rows[193][4].split())
        self.assertTrue({"LOCAL","LOCALE"} <= set(rows[194][4].split()))
        self.assertIn("PREFER", rows[195][4].split())
        self.assertEqual(len(rows[204][4].split()), 13)
        self.assertIn("RELIVE", rows[240][4].split())
        for level in range(193,241):
            row = rows[level]
            self.assertIsNone(row[3])
            self.assertTrue(any(len(w)==len(row[2]) for w in row[4].split()))
