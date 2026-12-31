"""Late level transitions and input retries in answer-list mode."""
import json
import os
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
from PIL import Image

from wordscaper.device import answer_list as mode
from wordscaper.device.supervisor import Supervisor
from wordscaper.solver.answer_bank import load_answer_bank
from wordscaper.vision.level_button import LevelButton


def recorded(key,index):
    if not os.getenv(key):
        pytest.skip(f"Supply {key} for the recorded transition")
    with ZipFile(os.environ[key]) as archive:
        row = json.loads(archive.read("session.json"))["frames"][index]
        with archive.open(row["path"]) as stream:
            frame = Image.open(stream).convert("RGB")
        frame.info.update(row)
        return frame


def test_timed_out_contact_then_late_board(monkeypatch):
    home = recorded("WORDSCAPER_1622_HOME_ZIP",0)
    board = recorded("WORDSCAPER_1622_ZIP",-1)
    bank = load_answer_bank("data/wordscapes_answers.json")
    supervisor = Supervisor(Mock(dropped=0))
    supervisor.level = 1621
    args = SimpleNamespace(_control=supervisor,_perpetual_active=True,max_words=0,tesseract_cmd=None)
    stop = Event()
    native = Mock()
    def capture():
        if native.capture.call_count<=2:
            return home
        stop.set()
        return board
    native.capture.side_effect = capture
    native.capture_fresh.return_value = home
    clock = iter([0,8])
    monkeypatch.setattr(mode.ui,"time",SimpleNamespace(monotonic=lambda:next(clock),sleep=lambda _:None))
    detector = Mock(wraps=mode.ui.detect_level_button)
    monkeypatch.setattr(mode.ui,"detect_level_button",detector)
    monkeypatch.setattr(mode.ui,"completion_level",Mock(side_effect=AssertionError))
    monkeypatch.setattr(mode.ui,"clear_popups",Mock(side_effect=AssertionError))
    mode.play(native,args,stop,Mock(),bank)
    native.tap.assert_called_once()
    assert detector.call_count==2  # home and reconfirmation only
    assert supervisor.level==1622 and len(supervisor.list_pending)==11
    assert "FLUIDLY" in supervisor.list_pending


def test_retries_change_contact_then_cool_down(monkeypatch):
    monkeypatch.setattr(mode,"time",SimpleNamespace(monotonic=lambda:10))
    retry = mode.EntranceRetry()
    button = LevelButton(1622,(190,1050,340,86))
    native = SimpleNamespace(supports_held_tap=True)
    attempts = []
    for _ in range(3):
        point,options = retry.profile(button,native)
        attempts.append((point,options))
        retry.failed(None,point,options)
    assert attempts[0]==(button.center,{})
    assert attempts[1][1]["hold"]==.15
    assert button.center[0]<attempts[2][0][0]<530
    assert retry.waiting(1622,39)
    assert not retry.waiting(1623,39)
    assert not retry.waiting(1622,40)
    assert retry.profile(button,native)==attempts[0]


def test_ambiguous_wheel_requires_permitted_hint():
    frame = recorded("WORDSCAPER_1622_ZIP",-2)
    image = mode.ui.pil_to_bgr(frame)
    bank = load_answer_bank("data/wordscapes_answers.json")
    control = Supervisor(Mock(dropped=0))
    control.expected = 1622
    for hint in (None,4860,1621):
        assert mode.quick_board(frame,image,bank,hint,control,None) is None
    assert mode.quick_board(frame,image,bank,1622,control,None)[0]==1622


def test_escalation_checks_without_stale_hint_once_per_stage(monkeypatch):
    stop = Event()
    native = Mock()
    frame = Image.new("RGB",(720,1561))
    def capture():
        if native.capture.call_count==3:
            stop.set()
        return frame
    native.capture.side_effect = capture
    clock = iter([0,30,60,61])
    monkeypatch.setattr(mode,"time",SimpleNamespace(monotonic=lambda:next(clock),sleep=lambda _:None))
    for name in ("detect_star_rush_timeout","prize_dash_panel","detect_circled_close",
                 "detect_level_button","completion_level","clear_popups"):
        monkeypatch.setattr(mode.ui,name,Mock(return_value=None))
    monkeypatch.setattr(mode.ui,"special_screen_hints",lambda f:(False,False))
    identify = Mock(return_value=None)
    monkeypatch.setattr(mode,"identify",identify)
    control = Supervisor(Mock(dropped=0))
    args = SimpleNamespace(_control=control,_perpetual_active=True,max_words=0,
                           level=1621,tesseract_cmd=None)
    mode.play(native,args,stop,Mock(),[{"level":1621}])
    assert [call.args[3] for call in identify.call_args_list]==[1621,1621,None,1621]
    assert control.stage==60
    native.tap.assert_not_called()
