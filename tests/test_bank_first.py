from types import SimpleNamespace
import math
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
