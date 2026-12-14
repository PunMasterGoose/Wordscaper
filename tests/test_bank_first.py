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
