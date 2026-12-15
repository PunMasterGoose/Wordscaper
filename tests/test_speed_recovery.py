"""Regressions for slow navigation and a mislabeled, otherwise valid wheel."""
from unittest.mock import Mock
from PIL import Image, ImageDraw
import numpy as np

from wordscaper.vision import wheel, popups
from wordscaper.device import bank_first, wheel_recovery
from wordscaper.models import Cell, GridLayout, Tile, build_slots
from wordscaper.solver.lexicon import Lexicon


def _bowl_glyph(letter, bright):
    bg, ink = (32,255) if bright else (225,0)
    frame = Image.new("RGB",(160,160),(bg,)*3)
    d = ImageDraw.Draw(frame)
    d.rectangle((40,30,56,117),fill=(ink,)*3)
    d.rectangle((40,30,88,78),fill=(ink,)*3)
    d.rectangle((55,43,74,68),fill=(bg,)*3)
    if letter == "D":
        d.rectangle((74,65,88,112),fill=(ink,)*3)
        d.rectangle((40,101,88,117),fill=(ink,)*3)
    if letter == "R":
        d.line((63,76,87,116),fill=(ink,)*3,width=14)
    return np.asarray(frame),(40,30,49,88)


def test_geometric_p_correction_requires_upper_bowl_and_empty_lower_right():
    for bright in (True,False):
        img,box = _bowl_glyph("P",bright)
        assert wheel._correct_glyph_shape(img,box,("D",96)) == ("P",97.0)
        assert wheel._correct_glyph_shape(img,box,None) == ("P",97.0)
        for letter in ("D","R"):
            img,box = _bowl_glyph(letter,bright)
            assert wheel._correct_glyph_shape(img,box,(letter,92)) == (letter,92)


def level60():
    # Physical grid from the supplied overlay: 14 tiles, not catalog's 22.
    rows = ("...USE","....#.",".#####","..#.#.","###...")
    tiles = {}
    for r,row in enumerate(rows):
        for c,ch in enumerate(row):
            if ch != ".":
                cell = Cell(r,c)
                tiles[cell] = Tile(cell,22+114*c,250+114*r,106,106,
                                   filled=ch!="#",letter=None if ch=="#" else ch)
    layout = GridLayout(5,6,tiles,build_slots(tiles))
    image = np.zeros((1561,720,3),np.uint8)
    for t in tiles.values():
        image[t.y:t.y+t.height,t.x:t.x+t.width] = (20,210,20) if t.filled else 50
    glyphs = [wheel.WheelLetter(ch,x-25,y-42,50,84,90) for ch,x,y in [
        ("E",360,1025),("U",216,1134),("S",504,1134),("T",270,1303),("D",450,1303)]]
    catalog = [{"level":60,"wheel":"EPSTU","tile_count":22,
                "answers":["PET","PUT","UPS","USE","PEST","STEP","SETUP","UPSET"]}]
    return layout,image,glyphs,catalog


def test_recheck_after_four_misses_rebuilds_level60_queue(monkeypatch):
    from dataclasses import replace
    layout,image,wrong,catalog = level60()
    lexicon = Lexicon(["DUE","USED","DUET","USE","SETUP","UPSET","STEP","PUT","PET","UPS"])
    state = wheel_recovery.WheelRecoveryState()
    assert state.prepare(image,wrong,layout,catalog,lexicon,{},level=60)
    state.confirmed.add("USE")
    state.consecutive_misses = 4
    fixed = [replace(g,letter="P") if g.letter=="D" else g for g in wrong]
    read=Mock(return_value=fixed)
    monkeypatch.setattr(wheel_recovery,"detect_wheel_letters",read)
    assert wheel_recovery.recheck_recovery_wheel(state,image,catalog,lexicon,{})
    assert state.letters == "EPSTU" and state.confirmed == {"USE"}
    assert "UPSET" in state.pending() and all("D" not in w for w in state.pending())
    assert state.rechecked and not state.needs_recheck()
    assert read.call_args.kwargs["force_individual"] is True
    assert read.call_count == 1


def test_catalog_completion_does_not_wait_on_unfilled_variant(monkeypatch):
    layout,image,glyphs,catalog = level60()
    state = bank_first.BankFirstState(level=60,entry=catalog[0],reference=image,wheel=glyphs)
    state.anchors = bank_first.board_anchors(layout)
    state.confirmed.update(catalog[0]["answers"])
    monkeypatch.setattr(bank_first,"green_squares",lambda img:[])
    assert not bank_first.bank_navigation_ready(state,image,lambda *a:True)
    assert "unfilled" in state.fallback_reason
    state.completed=True
    assert bank_first.bank_navigation_ready(state,image,lambda *a:False)


def test_geometry_confirmations_only_carry_to_same_board(monkeypatch):
    layout,image,glyphs,_=level60()
    history=bank_first.VerifiedBoardWords()
    monkeypatch.setattr(bank_first,"green_squares",lambda img:[])
    history.remember(image,glyphs,layout,"USE",lambda *a:True)
    assert history.matching(image.copy(),lambda *a:True) == {"USE"}
    assert history.matching(image.copy(),lambda *a:False) == set()
    history.reset()
    assert history.matching(image,lambda *a:True) == set()


def test_catalog_failed_first_pass_does_not_repeat_whole_word_list(monkeypatch):
    layout,image,glyphs,catalog = level60()
    state = bank_first.BankFirstState(level=60,entry={"answers":["USE","SET"]},
                                      reference=image,wheel=glyphs)
    state.anchors = bank_first.board_anchors(layout)
    state.confirmed.add("USE")
    native=Mock()
    native.capture.return_value=image.copy()
    native.capture_fresh.return_value=image.copy()
    monkeypatch.setattr(bank_first,"green_squares",lambda img:[])
    now=[0.]
    def tick():
        now[0]+=.3
        return now[0]
    monkeypatch.setattr(bank_first.time,"monotonic",tick)
    monkeypatch.setattr(bank_first.time,"sleep",lambda *_:None)
    kwargs=dict(guard=lambda:None,tesseract_cmd=None,to_bgr=lambda x:x,
                same_surface=lambda *a:True,build_path=lambda w,wh:w,
                completion_level=lambda *a:None)
    assert bank_first.play_bank_first(native,image,[],state,**kwargs)[:2] == (False,False)
    assert "first catalog pass" in state.fallback_reason
    assert state.confirmed == {"USE"}
    native.swipe_points.assert_called_once()
    assert bank_first.play_bank_first(native,image,[],state,**kwargs)[:2] == (False,False)
    native.swipe_points.assert_called_once()


def test_nonresponsive_popup_latch_survives_outer_rescan(monkeypatch):
    frame=Image.new("RGB",(720,1561),(32,32,32))
    target=popups.Target("CIRCLED X",(483,1126))
    state=popups.PopupRetryState()
    native=Mock()
    native.capture_fresh.side_effect=[frame.copy(),frame.copy()]
    detect=Mock(return_value=target)
    monkeypatch.setattr(popups,"detect_popup",detect)
    monkeypatch.setattr(popups.time,"sleep",lambda *_:None)
    last=popups.clear_popups(native,frame,guard=lambda:None,retry_state=state)
    assert state.ignore(last)
    assert popups.clear_popups(native,frame.copy(),guard=lambda:None,retry_state=state).size == frame.size
    native.tap.assert_called_once()
    count=detect.call_count
    popups.clear_popups(native,frame.copy(),guard=lambda:None,retry_state=state)
    assert detect.call_count == count
    assert not state.ignore(Image.new("RGB",frame.size,(120,140,230)))


def test_verified_level_button_takes_priority_over_heading_ocr(monkeypatch):
    from dataclasses import replace
    layout,image,glyphs,catalog = level60()
    correct = [replace(g,letter="P") if g.letter=="D" else g for g in glyphs]
    state = bank_first.BankFirstState(level=60)
    state.confirmed.update(catalog[0]["answers"])
    header = Mock(return_value=39)
    monkeypatch.setattr(bank_first,"detect_level",header)
    monkeypatch.setattr(bank_first,"detect_wheel_letters",lambda *a,**k:correct)
    native=Mock()
    bank_first.play_bank_first(native,image,catalog,state,guard=lambda:None,
                               tesseract_cmd=None,to_bgr=lambda x:x,same_surface=lambda *a:False,
                               build_path=None,completion_level=None,opened_level=60)
    assert state.level == 60
    assert state.entry == catalog[0]
    header.assert_not_called()
    native.swipe_points.assert_not_called()
