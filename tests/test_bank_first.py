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
