"""The Star Rush expiration modal must never spend coins to save the streak."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw, ImageFont
import numpy as np

from wordscaper.vision import popups


def font(size):
    for name in ("DejaVuSans-Bold.ttf","arialbd.ttf"):
        try:
            return ImageFont.truetype(name,size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def timeout_frame(heading="TIME RAN OUT!", left="LOSE BONUS", right="SAVE BONUS",
                  shift=0):
    frame=Image.new("RGB",(720,1561),(9,25,33))
    draw=ImageDraw.Draw(frame)
    draw.rounded_rectangle((55,322+shift,665,1019+shift),radius=16,fill=(26,22,84))
    draw.rectangle((50,325+shift,670,423+shift),fill=(160,20,25))
    draw.text((360,371+shift),heading,font=font(48),fill=(255,230,138),anchor="mm")
    for x,label,color in ((75,left,(226,49,61)),(368,right,(8,213,68))):
        draw.rounded_rectangle((x,895+shift,x+278,970+shift),radius=38,
                               fill=color,outline="white",width=4)
        if x==75:
            draw.text((x+139,932+shift),label,font=font(30),fill="white",anchor="mm")
        else:
            draw.text((x+18,932+shift),label,font=font(24),fill="white",anchor="lm")
            draw.text((x+253,932+shift),"100",font=font(24),fill="white",anchor="rm")
    return frame


class StarRushTests(TestCase):
    def test_exact_labels_and_scaling_with_real_ocr(self):
        cmd=popups.resolve_tesseract_cmd(None,required=False)
        if not cmd:
            self.skipTest("Tesseract unavailable")
        for shift,scale in ((0,1),(-60,.75),(65,1.25)):
            with self.subTest(shift=shift,scale=scale):
                frame=timeout_frame(shift=shift).resize((round(720*scale),round(1561*scale)))
                hit=popups.detect_star_rush_timeout(frame,cmd)
                self.assertIsNotNone(hit)
                self.assertEqual(hit.label,"STAR RUSH LOSE BONUS")
                self.assertLessEqual(abs(hit.center[0]-round(214*scale)),8)
                self.assertLessEqual(abs(hit.center[1]-round((932+shift)*scale)),8)

    def test_colors_and_similar_labels_never_authorize_a_tap(self):
        frame=timeout_frame()
        self.assertIsNotNone(popups.star_rush_buttons(frame))
        for readings in (["TIMEOUT","LOSEBONUS","SAVEBONUS"],
                         ["TIMERANOUT","SAVEBONUS","LOSEBONUS"],
                         ["TIMERANOUT","LOSEBONUSES","SAVEBONUS"],
                         ["TIMERANOUT","LOSEBONUS","BUYCOINS"]):
            with self.subTest(readings=readings), \
                patch.object(popups,"resolve_tesseract_cmd",return_value="tesseract"), \
                patch.object(popups,"_ocr",side_effect=readings):
                self.assertIsNone(popups.detect_star_rush_timeout(frame))

    def test_confirmation_requires_matching_title_controls_and_streak_text(self):
        frame=timeout_frame(heading="ARE YOU SURE?")
        for body, expected in (("YOUWILLLOSEYOURSTREAKBONUSSTARSAGAIN", True),
                               ("AREYOUSUREDELETEACCOUNT", False),
                               ("BONUSSTARS", False)):
            with self.subTest(body=body), \
                patch.object(popups,"resolve_tesseract_cmd",return_value="tess"), \
                patch.object(popups,"_ocr",side_effect=[
                    "AREYOUSURE?","LOSEBONUS","SAVEBONUS",body]):
                target=popups.detect_star_rush_timeout(frame)
                self.assertEqual(target is not None,expected)
                if expected:
                    self.assertEqual(target.label,"STAR RUSH CONFIRM LOSE BONUS")
                    self.assertLess(target.center[0],frame.width/2)

    def test_two_distinct_stages_at_unchanged_button_position(self):
        first=timeout_frame()
        second=timeout_frame(heading="ARE YOU SURE?")
        ImageDraw.Draw(second).text((360,800),"Your streak and BONUS STARS",font=font(28),
                                    fill="white",anchor="mm")
        cleared=Image.new("RGB",first.size,(14,40,45))
        native=Mock()
        native.capture_fresh.side_effect=[first.copy(),second,second.copy(),cleared]
        one=popups.Target("STAR RUSH LOSE BONUS",(214,932))
        two=popups.Target("STAR RUSH CONFIRM LOSE BONUS",(214,932))
        with patch.object(popups.time,"sleep"), \
                patch.object(popups,"detect_popup",side_effect=[one,one,two,two,None]):
            result=popups.clear_popups(native,first,guard=lambda:None,
                                       retry_state=popups.PopupRetryState())
        self.assertIs(result,cleared)
        self.assertEqual(native.tap.call_count,2)
        for call in native.tap.call_args_list:
            self.assertEqual(call.args[1],(214,932))

    def test_fresh_confirmed_decline_only(self):
        frame=timeout_frame()
        fresh=frame.copy()
        cleared=Image.new("RGB",frame.size,(14,40,45))
        native=Mock()
        native.capture_fresh.side_effect=[fresh,cleared]
        with patch.object(popups.time,"sleep"), \
             patch.object(popups,"detect_popup",side_effect=[
                 popups.Target("STAR RUSH LOSE BONUS",(214,932)),
                 popups.Target("STAR RUSH LOSE BONUS",(214,932)),None]):
            self.assertIs(popups.clear_popups(native,frame,guard=lambda:None),cleared)
        native.tap.assert_called_once_with(fresh,(214,932))

    def test_changed_control_never_taps(self):
        frame=timeout_frame()
        fresh=timeout_frame(left="SAVE BONUS",right="LOSE BONUS")
        native=Mock()
        native.capture_fresh.return_value=fresh
        decline=popups.Target("STAR RUSH LOSE BONUS",(214,932))
        with patch.object(popups,"detect_popup",side_effect=[decline,None]):
            self.assertIs(popups.clear_popups(native,frame,guard=lambda:None),fresh)
        native.tap.assert_not_called()

    def test_router_handles_timeout_before_home_and_autolaunch(self):
        from wordscaper.device import runner
        from wordscaper.vision.startup import game_screen_ready
        frame=timeout_frame()
        stop=Event()
        native=Mock()
        native.capture.return_value=frame
        keys=Mock()
        keys.wait_to_start.return_value=True
        target=popups.Target("STAR RUSH LOSE BONUS",(214,932))
        def clear(*a,**k):
            stop.set()
            return Image.new("RGB",frame.size)
        home=Mock(side_effect=AssertionError("timeout must precede home probing"))
        solver=Mock(side_effect=AssertionError("timeout must precede grid solving"))
        with TemporaryDirectory() as tmp:
            root=Path(tmp); dictionary=root/"dict.txt";dictionary.write_text("CAT\n")
            args=SimpleNamespace(dictionary=dictionary,answer_bank=None,max_words=0,
                                 tesseract_cmd=None,max_solutions=25)
            with patch.multiple(runner,Hotkeys=Mock(return_value=keys),DIAGNOSTICS=root/"diag",
                load_answer_bank=Mock(return_value=[]),pil_to_bgr=Mock(side_effect=np.asarray),
                detect_star_rush_timeout=Mock(return_value=target),clear_popups=Mock(side_effect=clear),
                detect_level_button=home,play_bank_first=solver,analyze_image=solver,
                wait_for_recovery=Mock(side_effect=lambda *a,**k:stop.set())):
                runner.run_interactive(native,args,stop)
            home.assert_not_called()
            solver.assert_not_called()
        with patch("wordscaper.vision.startup.detect_star_rush_timeout",return_value=target):
            self.assertEqual(game_screen_ready(frame),"Star Rush timeout")
