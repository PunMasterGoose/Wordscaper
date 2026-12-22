"""Regression checks for an animated Word Drop entrance over bright scenery."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wordscaper.vision import special
from wordscaper.vision.level_button import LevelScreenProbe


def _font(size):
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf"):
        try:
            return ImageFont.truetype(name,size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def bright_bonus():
    # Deliberately similar background and button colors: a connected green
    # component is not reliable, and the lower label crop includes the rim.
    frame = Image.new("RGB", (720, 1561), (10, 206, 158))
    draw = ImageDraw.Draw(frame)
    draw.rounded_rectangle((231,1107,489,1189), radius=17, fill=(2,221,111),
                           outline="white", width=2)
    draw.rounded_rectangle((190,1050,530,1136), radius=43, fill=(16,117,92),
                           outline="white", width=2)
    draw.rounded_rectangle((200,1060,520,1126), radius=31, outline=(0,220,117), width=3)
    font = _font(37)
    draw.text((360,1094), "BONUS LEVEL", font=font, fill="white", anchor="mm")
    draw.text((360,1160), "WORD DROP", font=_font(29),
              fill="white", anchor="mm")
    return frame


class BonusLabelsTests(TestCase):
    def test_edge_punctuation_does_not_hide_exact_labels(self):
        frame = bright_bonus()
        with patch.object(special, "resolve_tesseract_cmd", return_value="tesseract"), \
             patch.object(special, "_read", side_effect=["|BONUSLEVEL}", "|WORDDROP}"]):
            self.assertIsNotNone(special.word_drop_entry(frame))

    def test_similar_nonbonus_labels_still_rejected(self):
        frame = bright_bonus()
        for heading, label in [("BONUSCOINS", "WORDDROP"), ("BONUSLEVEL", "WORDDROPS"),
                               ("BONUSLEVEL", "SHOP"), ("BONUSLEVEL", "WORD|DROP")]:
            with self.subTest(heading=heading,label=label), \
                 patch.object(special, "resolve_tesseract_cmd", return_value="tesseract"), \
                 patch.object(special, "_read", side_effect=lambda f,b,*a,**k:
                              heading if b[3] <= .73 else label):
                self.assertIsNone(special.word_drop_entry(frame))

    def test_real_ocr_on_bright_raised_entrance(self):
        cmd = special.resolve_tesseract_cmd(None, required=False)
        if not cmd:
            self.skipTest("Tesseract unavailable")
        point = special.word_drop_entry(bright_bonus(),cmd)
        self.assertIsNotNone(point)
        self.assertLessEqual(abs(point[1]-1094),12)


class BonusRouterTests(TestCase):
    def test_bonus_beats_pending_home_and_retries_unconsumed_tap(self):
        from wordscaper.device import runner
        puzzle = Image.new("RGB",(720,1561),(25,20,15))
        pending = Image.new("RGB",puzzle.size,(35,50,55))
        bonus = bright_bonus()
        stop = Event()
        native = Mock()
        frames = iter([puzzle,pending,bonus,bonus])

        def capture():
            frame = next(frames,None)
            if frame is None:
                stop.set()
                return bonus
            return frame

        native.capture.side_effect = capture
        native.capture_fresh.return_value = bonus
        native.tap.side_effect = lambda *a: stop.set() if native.tap.call_count == 2 else None
        hotkeys = Mock()
        hotkeys.wait_to_start.return_value = True

        def regular(native,frame,entries,state,**kwargs):
            self.assertIs(frame,puzzle)
            state.entry = {"level":240,"answers":["CAT"]}
            state.level = 240
            state.reference = np.asarray(puzzle)
            return True,True,frame

        bank = Mock(side_effect=regular)
        numbered = Mock(return_value=LevelScreenProbe(waiting_for_label=True))
        grid = Mock(side_effect=AssertionError("bonus navigation must not scan a grid"))
        entry = Mock(side_effect=lambda frame,*a: (360,1094) if frame is bonus else None)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dictionary = root/"dict.txt"
            dictionary.write_text("CAT\n",encoding="utf-8")
            args = SimpleNamespace(dictionary=dictionary,answer_bank=None,max_words=0,
                                   tesseract_cmd=None,max_solutions=25)
            with patch.multiple(
                runner,Hotkeys=Mock(return_value=hotkeys),DIAGNOSTICS=root/"diag",
                load_answer_bank=Mock(return_value=[]),detect_circled_close=Mock(return_value=None),
                # Simulate an animated rim that defeats the cheap hints.
                special_screen_hints=Mock(return_value=(False,False)),
                word_drop_entry=entry,word_drop_count=Mock(return_value=None),
                detect_level_button=numbered,level_screen_geometry_hint=Mock(return_value=True),
                red_boxes=Mock(return_value=[]),red_timer=Mock(return_value=False),
                red_layout=Mock(return_value=None),completion_level=Mock(return_value=None),
                pil_to_bgr=Mock(side_effect=np.asarray),same_identity=Mock(return_value=True),
                clear_popups=Mock(side_effect=lambda n,f,**k:f),play_bank_first=bank,
                analyze_image=grid,wait_for_recovery=Mock(),prize_dash_panel=Mock(return_value=None),
                # Initial scan reads no home button. The pending scan is the
                # positive logo/unreadable LEVEL guard immediately before bonus.
            ):
                numbered.side_effect = lambda im,**k: (LevelScreenProbe(waiting_for_label=True)
                    if np.array_equal(im,np.asarray(pending)) else None)
                runner.run_interactive(native,args,stop)
        bank.assert_called_once()
        grid.assert_not_called()
        self.assertEqual(native.tap.call_count,2)
        self.assertTrue(args._drop_session_active)
        self.assertFalse(getattr(args,"_drop_entry_blocked",False))
        for call in native.tap.call_args_list:
            self.assertEqual(call.args[1],(360,1094))
