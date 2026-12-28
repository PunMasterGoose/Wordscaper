from types import SimpleNamespace
import math
import pytest
import cv2
import numpy as np
from wordscaper.device.bank_first import (
    BankFirstState, exact_catalog_entry, complete_wheel, green_squares,
    stable_new_squares, same_header,
)
from wordscaper.solver.answer_bank import load_answer_bank


def wheel(letters):
    return [SimpleNamespace(letter=ch,center=(360+150*math.cos(i*2*math.pi/len(letters)),
                    1150+150*math.sin(i*2*math.pi/len(letters))))
            for i,ch in enumerate(letters)]


def test_level_27_exact_lookup_does_not_require_grid():
    entries = load_answer_bank("data/wordscapes_answers.json")
    entry = exact_catalog_entry(entries,27,wheel("EERVY"))
    assert set(entry["answers"]) == {"EVE","EYE","RYE","VEER","VERY","EVERY"}
    assert exact_catalog_entry(entries,27,wheel("EERVA")) is None
    assert exact_catalog_entry(entries,28,wheel("EERVY")) is None
    assert exact_catalog_entry(entries,27,wheel("ERVY")) is None


def test_complete_wheel_rejects_missing_glyph():
    image = np.zeros((1561,720,3),np.uint8)
    glyphs = wheel("EERVY")
    assert complete_wheel(glyphs,image)
    assert not complete_wheel(glyphs[:-1],image)


def test_green_progress_must_be_stable_and_new():
    image = np.full((1561,720,3),(45,120,65),np.uint8)
    cv2.rectangle(image,(120,300),(200,380),(18,210,20),-1)
    old = green_squares(image)
    assert len(old) == 1
    cv2.rectangle(image,(210,300),(290,380),(18,210,20),-1)
    current = green_squares(image)
    assert len(current) == 2
    assert stable_new_squares(old,current,current,5)
    assert not stable_new_squares(old,current,old,5)
    assert not stable_new_squares(old,old,old,5)


def test_header_change_and_state_reset():
    a = np.zeros((1561,720,3),np.uint8)
    cv2.putText(a,"LEVEL 27",(245,146),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
    b = np.zeros_like(a)
    assert same_header(a,a)
    assert not same_header(a,b)
    state = BankFirstState()
    state.observe(27)
    state.attempted.add("EVERY")
    state.exhausted = True
    state.observe(27)
    assert state.exhausted and state.attempted == {"EVERY"}
    state.observe(28)
    assert not state.exhausted and not state.attempted


def test_bank_first_keeps_unconfirmed_words_for_bounded_retry():
    state = BankFirstState()
    state.observe(27)
    state.entry = {"answers": ["EVERY","VEER","VERY","EVE","EYE","RYE"]}
    state.confirmed.update(["EVERY","VEER","VERY","EVE","EYE"])
    state.attempts["RYE"] = 1
    assert state.pending() == ["RYE"]
    state.observe(27)
    assert state.pending() == ["RYE"]
    state.attempts["RYE"] = 3
    assert state.pending() == []
    state.observe(28)
    assert state.entry is None and not state.attempts and not state.confirmed


def test_transient_wheel_ocr_does_not_reset_matched_level(monkeypatch):
    from wordscaper.device import bank_first
    state = BankFirstState()
    state.observe(27)
    state.entry = {"answers":["EVERY","RYE"]}
    state.confirmed.add("EVERY")
    state.attempts["EVERY"] = 1
    state.reference = np.zeros((1561,720,3),np.uint8)
    state.wheel = wheel("EERVY")
    monkeypatch.setattr(bank_first,"same_header",lambda *a: False)
    monkeypatch.setattr(bank_first,"detect_level",lambda *a,**k: 27)
    monkeypatch.setattr(bank_first,"detect_wheel_letters",lambda *a,**k: wheel("ERVY"))
    result = bank_first.play_bank_first(
        None,state.reference,load_answer_bank("data/wordscapes_answers.json"),state,
        guard=lambda:None,tesseract_cmd=None,to_bgr=lambda x:x,
        same_surface=lambda *a:False,build_path=None,completion_level=None)
    assert result[0] is False
    assert state.pending() == ["RYE"] and state.confirmed == {"EVERY"}


def test_freshly_opened_level_supplies_missing_heading(monkeypatch):
    from wordscaper.device import bank_first
    state = BankFirstState()
    image = np.zeros((1561,720,3),np.uint8)
    glyphs = wheel("EERVY")
    monkeypatch.setattr(bank_first,"detect_level",lambda *a,**k:None)
    monkeypatch.setattr(bank_first,"detect_wheel_letters",lambda *a,**k:glyphs)
    state.observe(27)
    state.confirmed.update({"EVERY","VEER","VERY","EVE","EYE","RYE"})
    result = bank_first.play_bank_first(
        None,image,load_answer_bank("data/wordscapes_answers.json"),state,
        guard=lambda:None,tesseract_cmd=None,to_bgr=lambda x:x,
        same_surface=lambda *a:False,build_path=None,completion_level=None,
        opened_level=27)
    assert result[0] is False
    assert state.entry["level"] == 27 and state.exhausted



def test_missing_heading_on_freshly_opened_level_hands_off_without_swipe(monkeypatch):
    from unittest.mock import Mock
    from wordscaper.device import bank_first

    state = BankFirstState()
    image = np.zeros((1561,720,3),np.uint8)
    glyphs = wheel("EERVY")
    entries = [{"level":43, "wheel":"EERVY", "answers":["EVERY","RYE"]}]
    native = Mock()
    monkeypatch.setattr(bank_first, "detect_level", lambda *a, **k: None)
    monkeypatch.setattr(bank_first, "detect_wheel_letters", lambda *a, **k: glyphs)
    def missing_grid(*a, **k):
        raise ValueError("No connected crossword grid detected")
    monkeypatch.setattr(bank_first, "detect_grid", missing_grid)
    result = bank_first.play_bank_first(
        native, image, entries, state, guard=lambda:None, tesseract_cmd=None,
        to_bgr=lambda x:x, same_surface=lambda *a:True, build_path=None,
        completion_level=None, opened_level=43,
    )
    assert result[0:2] == (False, False)
    assert state.level == 43
    assert "heading" in state.fallback_reason
    native.swipe_points.assert_not_called()


def test_bank_first_retained_match_has_bounded_stall_and_sticky_fallback(monkeypatch):
    from unittest.mock import Mock
    from wordscaper.device import bank_first

    state = BankFirstState()
    state.observe(43)
    state.entry = {"answers":["EVERY","RYE"]}
    state.confirmed.add("RYE")
    screen = object()
    stalled = Mock(return_value=(True, False, screen))
    monkeypatch.setattr(bank_first, "_play_bank_first", stalled)
    assert bank_first.play_bank_first(None, screen, [], state)[0]
    assert state.fallback_reason is None
    assert not bank_first.play_bank_first(None, screen, [], state)[0]
    assert state.fallback_reason is not None
    assert state.confirmed == {"RYE"}
    assert not bank_first.play_bank_first(None, screen, [], state)[0]
    assert stalled.call_count == 2
    state.observe(43)
    assert state.fallback_reason is not None
    state.observe(44)
    assert state.fallback_reason is None and state.stalled_scans == 0


def test_bank_first_progress_resets_stall_and_exhaustion_falls_back():
    state = BankFirstState()
    state.observe(43)
    state.entry = {"answers":["EVERY","RYE"]}
    state.note_scan(False)
    state.note_scan(True)
    state.note_scan(False)
    assert state.stalled_scans == 1 and state.fallback_reason is None
    state.exhausted = True
    state.note_scan(False)
    assert "exhausted" in state.fallback_reason


def test_runner_hands_off_to_geometry_in_same_scan(tmp_path):
    from PIL import Image
    from threading import Event
    from unittest.mock import Mock, patch
    from wordscaper.device import runner

    frame = Image.new("RGB", (720,1561))
    dictionary = tmp_path / "dictionary.txt"
    dictionary.write_text("CAT\n", encoding="utf-8")
    args = SimpleNamespace(dictionary=dictionary, answer_bank=None, max_words=0,
                           max_solutions=25, tesseract_cmd=None)
    native = Mock()
    native.capture.return_value = frame
    stop = Event()
    hotkeys = Mock()
    hotkeys.wait_to_start.return_value = True

    def bank_first(native, frame, entries, state, **kwargs):
        state.observe(43)
        state.entry = {"answers":["CAT"]}
        state.defer_to_geometry("simulated unreadable heading")
        return False, False, frame

    def regular(*a, **k):
        stop.set()
        raise runner.StopRequested()

    geometry = Mock(side_effect=regular)
    with patch.multiple(
        runner, Hotkeys=Mock(return_value=hotkeys), DIAGNOSTICS=tmp_path/"diagnostics",
        load_answer_bank=Mock(return_value=[]), detect_circled_close=Mock(return_value=None),
        special_screen_hints=Mock(return_value=(False,False)),
        word_drop_count=Mock(return_value=None), completion_level=Mock(return_value=None),
        detect_level_button=Mock(return_value=None), pil_to_bgr=Mock(return_value=frame),
        clear_popups=Mock(return_value=frame), play_bank_first=bank_first,
        open_level_if_visible=Mock(return_value=(frame,None)), analyze_image=geometry,
        wait_for_recovery=Mock(side_effect=lambda *a,**k:stop.set()),
    ):
        runner.run_interactive(native, args, stop)
    geometry.assert_called_once()
    native.swipe_points.assert_not_called()



def _level43_live_scan():
    """The 22 visible cells and wheel coordinates from the user's log."""
    from wordscaper.models import Cell, Tile, GridLayout, build_slots

    rows = ["..####..", "#.#..#..", "###.###.", "#.#.#.#.", "#...####"]
    tiles = {Cell(r,c): Tile(Cell(r,c),100+60*c,230+60*r,55,55)
             for r,row in enumerate(rows) for c,ch in enumerate(row) if ch == "#"}
    layout = GridLayout(5,8,tiles,build_slots(tiles))
    glyphs = [SimpleNamespace(letter=letter,center=(x,y)) for letter,x,y in [
        ("O",359,1025),("F",219,1134),("T",502,1134),("E",273,1303),("N",448,1303),
    ]]
    return layout, glyphs


def test_headerless_level43_uses_unique_wheel_and_imperfect_board():
    from wordscaper.solver.answer_bank import near_catalog_entry
    layout, glyphs = _level43_live_scan()
    entries = load_answer_bank("data/wordscapes_answers.json")
    assert layout.occupied_count == 22
    assert complete_wheel(glyphs,np.zeros((1561,720,3),np.uint8))
    hint = near_catalog_entry(entries,"EFNOT",layout)
    assert hint is not None and hint["level"] == 43 and hint["tile_count"] == 23
    assert set(hint["answers"]) == {"NOT","ONE","TEN","TOE","TON","FONT","NOTE","TONE","OFTEN"}
    assert near_catalog_entry(entries,"EFNOT",layout,level=44) is None
    assert near_catalog_entry(entries,"EENOT",layout) is None
    assert near_catalog_entry(entries+[{**hint,"level":9999}],"EFNOT",layout) is None


def test_physical_board_anchor_accepts_filled_tiles_but_rejects_dim_overlay():
    from wordscaper.device.bank_first import board_anchors,same_board
    layout,_ = _level43_live_scan()
    anchors = board_anchors(layout)
    reference = np.zeros((1561,720,3),np.uint8)
    for tile in layout.tiles.values():
        reference[tile.y:tile.y+tile.height,tile.x:tile.x+tile.width] = 235
    current = reference.copy()
    green = []
    for tile in list(layout.tiles.values())[:10]:
        current[tile.y:tile.y+tile.height,tile.x:tile.x+tile.width] = (20,210,20)
        green.append((*tile.center,tile.width))
    assert same_board(reference,current,anchors,green)
    assert not same_board(reference,reference//3,anchors)


@pytest.mark.parametrize("conflict", [False, True])
def test_headerless_catalog_recovery_plays_nine_words_without_csp(monkeypatch, conflict):
    from unittest.mock import Mock
    from wordscaper.device import bank_first
    layout, glyphs = _level43_live_scan()
    entries = load_answer_bank("data/wordscapes_answers.json")
    current = np.zeros((1561,720,3),np.uint8)
    for tile in layout.tiles.values():
        current[tile.y:tile.y+tile.height,tile.x:tile.x+tile.width] = 235
    tiles = list(layout.tiles.values())
    submitted = []
    speeds = []

    def swipe(frame, word, **kwargs):
        t = tiles[len(submitted)]
        speeds.append(kwargs["accelerate"])
        submitted.append(word)
        current[t.y:t.y+t.height,t.x:t.x+t.width] = (20,210,20)

        if conflict:
            return "mismatch"
        return "unknown" if len(submitted)==3 else "match"

    def squares(image):
        return [(*t.center,t.width) for t in tiles
                if tuple(image[t.y+5,t.x+5]) == (20,210,20)]

    native = Mock()
    native.capture.side_effect = lambda:current.copy()
    native.capture_fresh.side_effect = lambda *a, **k:current.copy()
    native.swipe_points.side_effect = swipe
    monkeypatch.setattr(bank_first,"detect_level",lambda *a,**k:None)
    monkeypatch.setattr(bank_first,"detect_grid",lambda *a,**k:layout)
    monkeypatch.setattr(bank_first,"detect_wheel_letters",lambda *a,**k:glyphs)
    monkeypatch.setattr(bank_first,"green_squares",squares)
    monkeypatch.setattr(bank_first.time,"sleep",lambda *a:None)
    state = BankFirstState()
    handled, progressed, _ = bank_first.play_bank_first(
        native,current.copy(),entries,state,guard=lambda:None,tesseract_cmd=None,
        to_bgr=lambda x:x,same_surface=lambda *a:True,
        build_path=lambda word,wheel:word,completion_level=lambda *a:None,
    )
    if conflict:
        assert not state.confirmed and len(submitted) == 1
        assert state.fallback_reason and not handled and not progressed
        return
    assert handled and progressed and state.level == 43
    assert speeds == [False,False,True,False,False,True,True,True,True]
    assert state.anchors and not state.fallback_reason
    assert len(submitted) == len(set(submitted)) == 9
    assert state.confirmed == set(submitted) == set(state.entry["answers"])


def test_tile_face_green_detection_recovers_merged_contours(monkeypatch):
    from wordscaper.device import bank_first
    layout,_ = _level43_live_scan()
    state = BankFirstState()
    state.anchors = bank_first.board_anchors(layout)
    image = np.zeros((1561,720,3),np.uint8)
    tiles = list(layout.tiles.values())[:3]
    for t in tiles:
        image[t.y:t.y+t.height,t.x:t.x+t.width] = (20,210,20)
    # A merged contour is not returned as an individual square.
    monkeypatch.setattr(bank_first,"green_squares",lambda *a:[])
    squares = bank_first.visible_green_squares(state,image)
    assert len(squares) == 3
    assert {p[:2] for p in squares} == {t.center for t in tiles}
    assert stable_new_squares([],squares,squares,3)


def test_recovery_reuses_fresh_geometry_observation_without_reocr(monkeypatch):
    from unittest.mock import Mock
    from wordscaper.device import bank_first
    layout,glyphs = _level43_live_scan()
    entries = load_answer_bank("data/wordscapes_answers.json")
    e = next(e for e in entries if e["level"] == 43)
    state = BankFirstState(level=43)
    state.confirmed.update(e["answers"])
    image = np.zeros((1561,720,3),np.uint8)
    grid_ocr = Mock(side_effect=AssertionError("unnecessary grid scan"))
    wheel_ocr = Mock(side_effect=AssertionError("unnecessary wheel scan"))
    monkeypatch.setattr(bank_first,"detect_level",lambda *a,**k:None)
    monkeypatch.setattr(bank_first,"detect_grid",grid_ocr)
    monkeypatch.setattr(bank_first,"detect_wheel_letters",wheel_ocr)
    result = bank_first.play_bank_first(
        Mock(),image,entries,state,guard=lambda:None,tesseract_cmd=None,
        to_bgr=lambda x:x,same_surface=lambda *a:True,
        build_path=None,completion_level=None,observed_layout=layout,observed_wheel=glyphs,
    )
    assert result[0:2] == (False,False)
    assert state.entry["level"] == 43 and state.exhausted
    grid_ocr.assert_not_called()
    wheel_ocr.assert_not_called()


def test_runner_reuses_failed_solver_observation_before_retry(tmp_path):
    from PIL import Image
    from threading import Event
    from unittest.mock import Mock, patch
    from wordscaper.device import runner

    frame = Image.new("RGB", (720,1561))
    dictionary = tmp_path/"dictionary.txt"
    dictionary.write_text("CAT\n", encoding="utf-8")
    args = SimpleNamespace(dictionary=dictionary, answer_bank=None, max_words=0,
                           max_solutions=25, tesseract_cmd=None)
    layout,glyphs = _level43_live_scan()
    stop = Event()
    native = Mock()
    native.capture.return_value = frame
    hotkeys = Mock()
    hotkeys.wait_to_start.return_value = True
    calls = []

    def bank_first(native, frame, entries, state, **kwargs):
        calls.append(kwargs)
        if "observed_layout" not in kwargs:
            return False,False,frame
        assert kwargs["observed_layout"] is layout and kwargs["observed_wheel"] is glyphs
        state.observe(43)
        state.entry = {"level":43,"answers":["OFTEN"]}
        state.confirmed.add("OFTEN")
        stop.set()
        return True,True,frame

    regular = Mock(return_value=({"solutions":[]},layout,glyphs))
    with patch.multiple(
        runner, Hotkeys=Mock(return_value=hotkeys), DIAGNOSTICS=tmp_path/"diagnostics",
        load_answer_bank=Mock(return_value=[]), detect_circled_close=Mock(return_value=None),
        special_screen_hints=Mock(return_value=(False,False)),
        word_drop_count=Mock(return_value=None), completion_level=Mock(return_value=None),
        detect_level_button=Mock(return_value=None), pil_to_bgr=Mock(return_value=frame),
        clear_popups=Mock(return_value=frame), play_bank_first=bank_first,
        open_level_if_visible=Mock(return_value=(frame,None)), analyze_image=regular,
        wait_for_recovery=Mock(side_effect=lambda *a,**k:stop.set()),
    ):
        runner.run_interactive(native,args,stop)
    assert len(calls) == 2
    regular.assert_called_once()



def test_verified_regular_recovery_skips_special_and_navigation_ocr(tmp_path):
    from PIL import Image
    from threading import Event
    from unittest.mock import Mock, patch
    from wordscaper.device import runner

    frame = Image.new("RGB",(720,1561))
    dictionary = tmp_path/"dictionary.txt"
    dictionary.write_text("CAT\n",encoding="utf-8")
    args = SimpleNamespace(dictionary=dictionary,answer_bank=None,max_words=0,
                           tesseract_cmd=None)
    native = Mock()
    native.capture.return_value = frame
    stop = Event()
    hotkeys = Mock()
    hotkeys.wait_to_start.return_value = True
    calls = []

    def bank_first(native,frame,entries,state,**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            state.observe(43)
            state.entry = {"level":43,"answers":["CAT"]}
            state.reference = np.asarray(frame)
        else:
            stop.set()
        return True,False,frame

    counter=Mock(return_value=None)
    hints=Mock(return_value=(False,False))
    button=Mock(return_value=None)
    completion=Mock(return_value=None)
    with patch.multiple(
        runner,Hotkeys=Mock(return_value=hotkeys),DIAGNOSTICS=tmp_path/"diagnostics",
        load_answer_bank=Mock(return_value=[]),detect_circled_close=Mock(return_value=None),
        special_screen_hints=hints,word_drop_count=counter,
        completion_level=completion,detect_level_button=button,pil_to_bgr=Mock(return_value=np.asarray(frame)),
        same_identity=Mock(return_value=True),play_bank_first=bank_first,
        wait_for_recovery=Mock(return_value=None),
    ):
        runner.run_interactive(native,args,stop)
    assert len(calls) == 2
    # The cheap entrance hint must run even on a retained wheel, but
    # expensive Word Drop counter OCR belongs only to the initial frame.
    assert hints.call_count == 2
    counter.assert_called_once()
    completion.assert_called_once()
    button.assert_called_once()


def test_known_absent_home_button_is_not_ocr_read_again():
    from PIL import Image
    from unittest.mock import Mock,patch
    from wordscaper.device import runner
    frame=Image.new("RGB",(720,1561))
    native=Mock()
    with patch.object(runner,"detect_level_button") as detect:
        result=runner.open_level_if_visible(native,frame,guard=lambda:None,already_scanned=True)
    assert result == (frame,None)
    detect.assert_not_called()
    native.tap.assert_not_called()


def test_recovery_backoff_remains_bounded():
    from wordscaper.device import runner
    assert runner.recovery_delay(1) < .5
    assert runner.recovery_delay(100) <= 3


def test_opened_level_grid_failure_rechecks_real_heading_before_fallback():
    from unittest.mock import Mock,patch
    from wordscaper.device import bank_first
    state=BankFirstState()
    image=np.zeros((1561,720,3),np.uint8)
    glyphs=wheel("BDEIIR")
    native=Mock()
    native.capture.return_value=image
    # We deliberately return before the first swipe via a guard; reaching
    # the capture means an independently read header rescued the catalog.
    with patch.object(bank_first,"detect_level",return_value=97) as heading, \
         patch.object(bank_first,"detect_wheel_letters",return_value=glyphs), \
         patch.object(bank_first,"detect_grid",side_effect=ValueError("No grid")), \
         patch.object(bank_first,"same_header",return_value=True):
        try:
            bank_first.play_bank_first(native,image,[{"level":97,"wheel":"BDEIIR",
                    "answers":["BID","BED"]}],state,guard=Mock(side_effect=RuntimeError("stop")),
                    tesseract_cmd=None,to_bgr=lambda a:a,same_surface=lambda *a:True,
                    build_path=None,completion_level=None,opened_level=97)
        except RuntimeError as exc:
            assert str(exc)=="stop"
        else:
            raise AssertionError("Verified catalog should reach the swipe guard")
    heading.assert_called_once()
    assert state.fallback_reason is None
    native.swipe_points.assert_not_called()
