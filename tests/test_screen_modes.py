"""Navigation must be routed from verified controls, never theme colors."""
from types import SimpleNamespace
from unittest.mock import Mock,patch
from threading import Event

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wordscaper.vision import special,wheel


def _home():
    im=Image.new("RGB",(720,1561),(112,67,58))
    d=ImageDraw.Draw(im)
    d.rounded_rectangle((190,1100,530,1185),radius=42,fill=(55,37,28),
                        outline=(0,220,103),width=12)
    d.rounded_rectangle((231,1180,489,1237),radius=14,fill=(0,220,103))
    try:
        font=ImageFont.load_default(size=39)
        d.text((360,1143),"BONUS LEVEL",font=font,fill="white",anchor="mm")
        font=ImageFont.load_default(size=34)
        d.text((360,1206),"WORD DROP",font=font,fill="white",anchor="mm")
    except TypeError: # Pillow 10.0
        for y in (1143,1206):
            for x in range(256,464,23):
                d.rectangle((x,y-11,x+10,y+11),fill="white")
    return im


def test_bonus_level_and_special_puzzle_variants_require_both_labels(monkeypatch):
    frame=_home()
    boxes=special.entry_button_boxes(frame)
    assert len(boxes)==1
    assert special.special_screen_hints(frame)[1]
    monkeypatch.setattr(special,"resolve_tesseract_cmd",lambda *a,**k:"tesseract")
    for heading in ("BONUSLEVEL","SPECIALPUZZLE","BONUSCOINS"):
        for lower in ("WORDDROP","SHOP"):
            values=iter([heading,lower])
            monkeypatch.setattr(special,"_read",lambda *a,**k:next(values,""))
            point=special.word_drop_entry(frame)
            if heading in {"BONUSLEVEL","SPECIALPUZZLE"} and lower=="WORDDROP":
                assert point is not None
                assert abs(point[0]-360)<5 and abs(point[1]-1143)<10
            else:
                assert point is None


def test_strict_wheel_does_not_ocr_a_single_background_glyph(monkeypatch):
    image=np.zeros((1561,720,3),np.uint8)
    monkeypatch.setattr(wheel,"resolve_tesseract_cmd",lambda *a,**k:"tesseract")
    monkeypatch.setattr(wheel,"_letter_components",lambda *a,**k:[(325,1310,60,90)])
    batch=Mock(side_effect=AssertionError("single background glyph must not reach OCR"))
    monkeypatch.setattr(wheel,"_read_glyph_batch",batch)
    assert wheel.detect_wheel_letters(image,require_ring=True)==[]
    batch.assert_not_called()


def test_regular_analysis_requires_complete_ring_before_grid(tmp_path,monkeypatch):
    from wordscaper.vision import analyze
    image=np.zeros((1561,720,3),np.uint8)
    monkeypatch.setattr(analyze,"detect_wheel_letters",lambda *a,**k:[
        wheel.WheelLetter("S",330,1310,55,80,90)
    ])
    grid=Mock(side_effect=AssertionError("scenery must not reach grid solver"))
    monkeypatch.setattr(analyze,"detect_grid",grid)
    try:
        analyze.analyze_image(image,tmp_path/"dictionary.txt",require_complete_wheel=True)
    except wheel.NoPlayableWheel:
        pass
    else:
        raise AssertionError("expected non-playable screen")
    grid.assert_not_called()


def test_completed_transition_does_not_fall_back_to_background_grid(tmp_path):
    from wordscaper.device import runner
    reward=Image.new("RGB",(720,1561),(90,40,20))
    home=Image.new("RGB",(720,1561),(220,100,50))
    dictionary=tmp_path/"dictionary.txt"
    dictionary.write_text("CAT\n",encoding="utf-8")
    args=SimpleNamespace(dictionary=dictionary,answer_bank=None,max_words=0,
                         max_solutions=25,tesseract_cmd=None)
    native=Mock()
    captures=[reward,home]
    native.capture.side_effect=lambda:captures.pop(0) if captures else home
    stop=Event()
    hotkeys=Mock()
    hotkeys.wait_to_start.return_value=True
    clock=[0]
    def tick():
        clock[0]+=13
        return clock[0]
    def wait(*a,**k):
        # Let the first post-completion navigation scan run.
        stop.set()
    grid=Mock(side_effect=AssertionError("confirmed completion must not analyze home scenery"))
    with patch.multiple(
        runner,Hotkeys=Mock(return_value=hotkeys),DIAGNOSTICS=tmp_path/"diagnostics",
        load_answer_bank=Mock(return_value=[]),detect_circled_close=Mock(return_value=None),
        special_screen_hints=Mock(return_value=(False,False)),
        word_drop_entry=Mock(return_value=None),word_drop_count=Mock(return_value=None),
        completion_level=Mock(side_effect=lambda im,*a:80 if im is reward else None),
        skip_completion=Mock(return_value=None),detect_level_button=Mock(return_value=None),
        detect_level=Mock(return_value=None),pil_to_bgr=Mock(side_effect=lambda im:np.asarray(im)),
        clear_popups=Mock(side_effect=lambda native,frame,**k:frame),
        analyze_image=grid,wait_for_recovery=Mock(side_effect=wait),
    ), patch.object(runner.time,"monotonic",tick):
        runner.run_interactive(native,args,stop)
    assert grid.call_count==0
    assert (tmp_path/"diagnostics"/"navigation_wait.png").exists()


def test_bonus_home_opens_even_after_an_earlier_bonus_latch(tmp_path,monkeypatch):
    from wordscaper.device import runner
    frame=_home()
    dictionary=tmp_path/"dictionary.txt"
    dictionary.write_text("CAT\n",encoding="utf-8")
    args=SimpleNamespace(dictionary=dictionary,answer_bank=None,max_words=0,
                         max_solutions=25,tesseract_cmd=None,_drop_entry_blocked=True)
    native=Mock()
    native.capture.return_value=frame
    native.capture_fresh.return_value=frame
    stop=Event()
    native.tap.side_effect=lambda *a:stop.set()
    hotkeys=Mock()
    hotkeys.wait_to_start.return_value=True
    values=iter(["BONUSLEVEL","WORDDROP","BONUSLEVEL","WORDDROP"])
    monkeypatch.setattr(special,"resolve_tesseract_cmd",lambda *a,**k:"tesseract")
    monkeypatch.setattr(special,"_read",lambda *a,**k:next(values,""))
    grid=Mock(side_effect=AssertionError("bonus entrance must not reach the crossword"))
    with patch.multiple(
        runner,Hotkeys=Mock(return_value=hotkeys),DIAGNOSTICS=tmp_path/"diagnostics",
        load_answer_bank=Mock(return_value=[]),detect_circled_close=Mock(return_value=None),
        detect_level_button=Mock(return_value=None),analyze_image=grid,
        wait_for_recovery=Mock(return_value=None),
    ):
        runner.run_interactive(native,args,stop)
    native.tap.assert_called_once()
    assert args._drop_session_active
    assert not args._drop_entry_blocked
    grid.assert_not_called()


def test_spurious_counter_without_wheel_does_not_latch_special_mode(tmp_path):
    from wordscaper.device import runner
    frame=Image.new("RGB",(720,1561),(220,100,50))
    dictionary=tmp_path/"dictionary.txt"
    dictionary.write_text("CAT\n",encoding="utf-8")
    args=SimpleNamespace(dictionary=dictionary,answer_bank=None,max_words=0,
                         max_solutions=25,tesseract_cmd=None,_drop_session_active=False)
    native=Mock()
    native.capture.return_value=frame
    stop=Event()
    hotkeys=Mock()
    hotkeys.wait_to_start.return_value=True
    regular=Mock(side_effect=lambda *a,**k:(stop.set() or (True,False,frame)))
    with patch.multiple(
        runner,Hotkeys=Mock(return_value=hotkeys),DIAGNOSTICS=tmp_path/"diagnostics",
        load_answer_bank=Mock(return_value=[]),detect_circled_close=Mock(return_value=None),
        special_screen_hints=Mock(return_value=(True,True)),
        word_drop_entry=Mock(return_value=None),word_drop_count=Mock(return_value=5),
        read_drop_wheel=Mock(return_value=[]),detect_wheel_letters=Mock(return_value=[]),
        completion_level=Mock(return_value=None),detect_level_button=Mock(return_value=None),
        pil_to_bgr=Mock(side_effect=lambda im:np.asarray(im)),play_bank_first=regular,
        clear_popups=Mock(side_effect=lambda native,frame,**k:frame),
        wait_for_recovery=Mock(side_effect=lambda *a,**k:stop.set()),
    ):
        runner.run_interactive(native,args,stop)
    regular.assert_called_once()
    native.tap.assert_not_called()
    native.swipe_points.assert_not_called()
    assert not args._drop_session_active
