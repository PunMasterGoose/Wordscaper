"""Known catalog levels retain their verified word pool during OCR recovery."""
import math
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import numpy as np
from wordscaper.device import wheel_recovery as recovery
from wordscaper.models import Cell, Tile, GridLayout, build_slots


class CatalogRecoveryGuardTests(TestCase):
    def setUp(self):
        self.image=np.zeros((1561,720,3),np.uint8)
        self.entry={"level":701,"wheel":"ACRT","answers":["CAT","ART","TAR"]}
        cells={(0,0),(0,1),(0,2),(1,1),(2,0),(2,1),(2,2)}
        tiles={Cell(r,c):Tile(Cell(r,c),200+70*c,300+70*r,65,65) for r,c in cells}
        self.layout=GridLayout(3,3,tiles,build_slots(tiles))
        self.wheel=self.ring("ACRT")
        self.bad=self.ring("ACJT")

    def ring(self, letters):
        return [SimpleNamespace(letter=ch,center=(360+150*math.cos(i*2*math.pi/len(letters)),
                     1150+150*math.sin(i*2*math.pi/len(letters)))) for i,ch in enumerate(letters)]

    def test_misread_wheel_cannot_generate_dictionary_candidates(self):
        state=recovery.WheelRecoveryState()
        lexicon=Mock()
        lexicon.candidates.side_effect=AssertionError("dictionary must not run")
        self.assertFalse(state.prepare(self.image,self.bad,self.layout,[self.entry],lexicon,{},level=701))
        self.assertEqual(state.pending(),[])
        self.assertTrue(state.prepare(self.image,self.wheel,self.layout,[self.entry],lexicon,{},level=701))
        self.assertEqual(set(state.pending()),set(self.entry["answers"]))
        lexicon.candidates.assert_not_called()

    def test_use_prior_wheel_only_when_glyph_pixels_still_match(self):
        bank=SimpleNamespace(level=701,reference=self.image,wheel=self.wheel)
        with patch.object(recovery,"detect_wheel_letters",return_value=self.bad) as read:
            result=recovery.verify_catalog_recovery_wheel(self.image,self.bad,[self.entry],701,
                                bank=bank,same_surface=lambda *a:True)
            self.assertEqual(result,self.wheel)
            read.assert_not_called()
            result=recovery.verify_catalog_recovery_wheel(self.image,self.bad,[self.entry],701,
                                bank=bank,same_surface=lambda *a:False)
            self.assertIsNone(result)
            read.assert_called_once_with(self.image,tesseract_cmd=None,force_individual=True,require_ring=True)

    def test_independent_exact_reread_can_recover_without_cached_wheel(self):
        with patch.object(recovery,"detect_wheel_letters",return_value=self.wheel):
            self.assertEqual(recovery.verify_catalog_recovery_wheel(self.image,self.bad,[self.entry],701),self.wheel)

    def test_uncovered_levels_keep_fallback(self):
        with patch.object(recovery,"detect_wheel_letters",side_effect=AssertionError("unneeded OCR")):
            self.assertIs(recovery.verify_catalog_recovery_wheel(self.image,self.bad,[self.entry],702),self.bad)
            self.assertIs(recovery.verify_catalog_recovery_wheel(self.image,self.bad,[self.entry],None),self.bad)
