"""A hidden level number is not fatal when every exact match has identical answers."""
from collections import Counter
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from test_cyan_numbered_crossword import sample, TOP
from wordscaper.device import red_play
from wordscaper.vision import red_crossword as red


class SharedNumberedCatalogTests(TestCase):
    def setUp(self):
        self.frame=sample()
        self.layout=red.red_layout(self.frame,timed=True)
        self.wheel=[SimpleNamespace(letter=c) for c in "ACRT"]
        self.lex=Mock()
        self.lex.candidates.side_effect=AssertionError("must not use dictionary")
        self.a={"level":801,"wheel":"ACRT","answers":["CAT","ART","TAR"]}
        self.b={"level":1801,"wheel":"TRCA","answers":["TAR","CAT","ART"]}
        self.c={"level":2801,"wheel":"ACRT","answers":["RAT","ART","CAT"]}
        self.state=red_play.RedPlayState(require_level=True,level_checked=True,layout=self.layout)

    def test_identical_sets_allow_safe_bank_only_without_fabricated_number(self):
        self.assertIsNone(red.infer_numbered_level([self.a,self.b],"ACRT",self.layout))
        scan=red_play._bank_scan(self.state,self.frame,self.layout,self.wheel,self.lex,[self.a,self.b],None)
        self.assertIsNone(self.state.level)
        self.assertIsNone(scan.level)
        self.assertEqual(scan.bank_status,"matched")
        self.assertEqual(scan.bank_levels,(801,1801))
        self.assertEqual(set(scan.bank_answers),{"CAT","ART","TAR"})
        self.assertEqual({c.word for c in scan.primary+scan.recovery},set(scan.bank_answers))
        self.state.scan=scan
        self.assertTrue(self.state.catalog_shape_verified())
        self.assertEqual(self.state.diagnostics()["possible_bank_levels"],[801,1801])
        self.lex.candidates.assert_not_called()

    def test_different_answer_sets_for_same_shape_still_wait(self):
        scan=red_play._bank_scan(self.state,self.frame,self.layout,self.wheel,self.lex,
                                [self.a,self.b,self.c],None)
        self.assertEqual(scan.bank_status,"unreadable-level")
        self.assertFalse(scan.primary+scan.recovery)
        self.lex.candidates.assert_not_called()

    def test_shape_wheel_and_count_safeguards(self):
        a,b=self.a,self.b
        self.assertIsNone(red.shared_numbered_catalog([a,b],"ACCT",self.layout))
        self.assertIsNone(red.shared_numbered_catalog([a,dict(b,answers=["CAT","ART"])],"ACRT",self.layout))
        self.assertIsNone(red.shared_numbered_catalog([dict(a,tile_count=90),dict(b,tile_count=90)],"ACRT",self.layout))
        self.assertIsNone(red.shared_numbered_catalog([a,b],"ACRT",self.layout,{"RAT"}))
        # A stale metadata count cannot make identical words acquire another identity.
        self.assertEqual(red.shared_numbered_catalog([dict(a,tile_count=5),b],"ACRT",self.layout),
                         ((801,1801),("ART","CAT","TAR")))

    def test_known_level_still_has_priority(self):
        self.state.level=801
        scan=red_play._bank_scan(self.state,self.frame,self.layout,self.wheel,self.lex,
                                [self.a,self.b,self.c],None)
        self.assertEqual(scan.level,801)
        self.assertEqual(scan.bank_status,"matched")
        self.assertEqual(scan.bank_levels,())
        self.assertEqual(set(scan.bank_answers),set(self.a["answers"]))
        self.lex.candidates.assert_not_called()
