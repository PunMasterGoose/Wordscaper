"""Regression tests for catalog-only colored puzzles and Prize Dash modals."""
import math
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock,patch

import numpy as np
from PIL import Image,ImageDraw,ImageFont
from wordscaper.models import Cell,Tile,GridLayout,build_slots
from wordscaper.vision import red_crossword as red, popups


def grid():
    tiles={}
    frame=Image.new("RGB",(720,1561),(25,54,85))
    d=ImageDraw.Draw(frame)
    for row in (0,2):
        for col in range(3):
            c=Cell(row,col)
            t=Tile(c,150+80*col,280+80*row,72,72)
            tiles[c]=t
            d.rounded_rectangle((t.x,t.y,t.x+t.width-1,t.y+t.height-1),radius=6,
                                fill=(216,222,229))
    return frame,GridLayout(3,3,tiles,build_slots(tiles))


def letters(text):
    return [SimpleNamespace(letter=c,center=(360+150*math.cos(i*math.tau/len(text)),
                  1150+150*math.sin(i*math.tau/len(text)))) for i,c in enumerate(text)]


class NumberedCatalogTests(TestCase):
    entries=[{"level":204,"wheel":"ACT","answers":["CAT","ACT"]},
             {"level":999,"wheel":"ACT","answers":["TAC"]}]

    def test_exact_numbered_wheel_never_consults_dictionary_or_other_levels(self):
        im,layout=grid()
        lexicon=Mock()
        lexicon.candidates.side_effect=AssertionError("bank should be exclusive")
        scan=red.scan_red_candidates(im,layout,letters("ACT"),lexicon,self.entries,level=204)
        self.assertEqual(scan.bank_status,"matched")
        self.assertEqual({c.word for c in scan.primary+scan.recovery},{"ACT","CAT"})
        lexicon.candidates.assert_not_called()

    def test_known_number_with_wrong_wheel_must_not_guess(self):
        im,layout=grid()
        lexicon=Mock()
        scan=red.scan_red_candidates(im,layout,letters("ABC"),lexicon,self.entries,level=204)
        self.assertEqual(scan.bank_status,"wheel-mismatch")
        self.assertFalse(scan.primary+scan.recovery)
        lexicon.candidates.assert_not_called()

    def test_ambiguous_rows_do_not_merge_variants(self):
        im,layout=grid()
        lexicon=Mock()
        entries=self.entries+[{"level":204,"wheel":"ACT","answers":["TAC"]}]
        scan=red.scan_red_candidates(im,layout,letters("ACT"),lexicon,entries,level=204)
        self.assertEqual(scan.bank_status,"ambiguous-level")
        self.assertFalse(scan.primary+scan.recovery)
        lexicon.candidates.assert_not_called()

    def test_unreadable_amber_level_waits_for_number(self):
        im,layout=grid()
        lexicon=Mock()
        scan=red.scan_red_candidates(im,layout,letters("ACT"),lexicon,self.entries,require_level=True)
        self.assertEqual(scan.bank_status,"unreadable-level")
        self.assertFalse(scan.primary+scan.recovery)
        lexicon.candidates.assert_not_called()

    def test_catalog_recovery_stays_within_level_even_if_slot_read_is_wrong(self):
        im,layout=grid()
        lex=Mock()
        with patch.object(red,"_cached_tile_letter",return_value="A"):
            scan=red.scan_red_candidates(im,layout,letters("ACT"),lex,self.entries,level=204)
        self.assertEqual(scan.bank_status,"matched")
        self.assertEqual({c.word for c in scan.primary+scan.recovery},{"CAT","ACT"})
        lex.candidates.assert_not_called()

    def test_regular_wheel_recovery_also_respects_exact_numbered_bank(self):
        from wordscaper.device import wheel_recovery
        im,layout=grid()
        lex=Mock()
        lex.candidates.side_effect=AssertionError("dictionary fallback on known level")
        state=wheel_recovery.WheelRecoveryState()
        self.assertTrue(state.prepare(np.asarray(im),letters("ACT"),layout,self.entries,lex,{},level=204))
        self.assertEqual(set(state.ranked),{"ACT","CAT"})
        lex.candidates.assert_not_called()

    def test_numbered_play_verifies_and_never_swipes_outside_bank(self):
        from wordscaper.device import red_play
        im,layout=grid()
        result=im.copy()
        d=ImageDraw.Draw(result)
        for t in layout.tiles.values():
            if t.cell.row==0:
                d.rectangle((t.x,t.y,t.x+t.width-1,t.y+t.height-1),fill=(242,121,37))
        native=Mock()
        native.capture.return_value=im
        native.capture_fresh.side_effect=[result,result.copy()]
        native.swipe_points.return_value="match"
        lex=Mock()
        lex.candidates.side_effect=AssertionError("not bank only")
        state=red_play.RedPlayState()
        with patch.object(red_play,"detect_wheel_letters",return_value=letters("ACT")), \
             patch.object(red_play,"red_numbered_level",return_value=204), \
             patch.object(red_play,"numbered_header_matches",return_value=True):
            ok,_=red_play.play_red_crossword(native,im,layout,state,guard=lambda:None,
                tesseract_cmd=None,to_bgr=np.asarray,same_surface=lambda *a:True,
                build_path=lambda w,wh:w,lexicon=lex,entries=self.entries)
        self.assertTrue(ok)
        self.assertEqual(state.level,204)
        self.assertIn(native.swipe_points.call_args.kwargs["target"],{"ACT","CAT"})
        lex.candidates.assert_not_called()


def modal(label):
    im=Image.new("RGB",(720,1561),(10,10,15))
    d=ImageDraw.Draw(im)
    d.rectangle((132,331,588,931),fill=(45,110,185))
    d.rounded_rectangle((200,840,520,915),radius=37,fill=(24,66,92),outline="white",width=5)
    try:
        font=ImageFont.truetype("DejaVuSans-Bold.ttf",39)
    except OSError:
        font=ImageFont.load_default()
    d.text((360,234),"PRIZE DASH",font=font,fill="white",anchor="mm")
    d.text((360,877),label,font=font,fill="white",anchor="mm")
    if label=="COLLECT":
        d.text((360,625),"COMPLETE!",font=font,fill="white",anchor="mm")
    return im


class PrizeDashTests(TestCase):
    def test_prize_reward_and_followup_detected_only_in_context(self):
        for label,reads,expected in [
                ("COLLECT",["PRIZEDASH","COLLECT","COMPLETE!"],"PRIZE DASH COLLECT"),
                ("PLAY",["PRIZEDASH","PLAY"],"PRIZE DASH OUTSIDE"),
                ("PLAY",["OTHERMODAL"],None)]:
            im=modal(label)
            panel=popups.prize_dash_panel(im)
            self.assertIsNotNone(panel)
            with patch.object(popups,"resolve_tesseract_cmd",return_value="tesseract"), \
                 patch.object(popups,"_ocr",side_effect=reads):
                target=popups.detect_prize_dash(im,panel=panel)
            if expected is None:
                self.assertIsNone(target)
            else:
                self.assertEqual(target.label,expected)
                if label=="COLLECT":
                    self.assertLess(abs(target.center[1]-877),8)
                else:
                    self.assertGreater(target.center[1],panel[2])
                    self.assertLess(target.center[1],1040)

    def test_collect_then_outside_are_independently_rechecked(self):
        collect=modal("COLLECT")
        follow=modal("PLAY")
        home=Image.new("RGB",collect.size,(240,230,130))
        native=Mock()
        native.capture_fresh.side_effect=[collect.copy(),follow,follow.copy(),home]
        first=popups.Target("PRIZE DASH COLLECT",(360,877))
        second=popups.Target("PRIZE DASH OUTSIDE",(86,986))
        with patch.object(popups,"detect_popup",side_effect=[first,first,second,second,None]), \
             patch.object(popups.time,"sleep"):
            final=popups.clear_popups(native,collect,guard=lambda:None,retry_state=popups.PopupRetryState())
        self.assertIs(final,home)
        self.assertEqual([c.args[1] for c in native.tap.call_args_list],[first.center,second.center])

    def test_no_prize_dash_on_normal_home_or_blank_board(self):
        for color in ((245,235,135),(25,54,85),(0,0,0)):
            im=Image.new("RGB",(720,1561),color)
            with patch.object(popups,"_ocr",side_effect=AssertionError("unnecessary OCR")):
                self.assertIsNone(popups.detect_prize_dash(im))


class HiddenHeadingCatalogTests(TestCase):
    def test_hidden_timer_heading_preserves_exact_opened_catalog(self):
        from wordscaper.device import red_play
        im,layout=grid()
        state=red_play.RedPlayState()
        lexicon=Mock()
        lexicon.candidates.side_effect=AssertionError('bank only')
        entries=NumberedCatalogTests.entries
        with patch.multiple(red_play,red_numbered_level=Mock(return_value=None),
                            amber_board=Mock(return_value=False),dark_board=Mock(return_value=False)):
            red_play._read_board_level(state,im,layout,None,204,entries,'ACT')
        self.assertEqual(state.level,204)
        self.assertTrue(state.require_level)
        scan=red_play._bank_scan(state,im,layout,letters('ACT'),lexicon,entries,None)
        self.assertEqual(scan.bank_status,'matched')
        self.assertEqual({c.word for c in scan.primary+scan.recovery},{'ACT','CAT'})
        lexicon.candidates.assert_not_called()

    def test_hidden_event_with_unmatched_wheel_does_not_adopt_level(self):
        from wordscaper.device import red_play
        im,layout=grid()
        state=red_play.RedPlayState()
        with patch.multiple(red_play,red_numbered_level=Mock(return_value=None),
                            amber_board=Mock(return_value=False),dark_board=Mock(return_value=False)):
            red_play._read_board_level(state,im,layout,None,204,NumberedCatalogTests.entries,'DOG')
        self.assertIsNone(state.level)
        self.assertFalse(state.require_level)
