"""Perpetual answer-list play must survive teardown without overriding F12."""
import asyncio
import json
import os
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

from PIL import Image
import pytest

from wordscaper.device import answer_list as mode, native_ios as ios
from wordscaper.vision import startup


def settings():
    keys = Mock()
    keys.stopped.return_value = keys.f12_pressed.return_value = False
    keys.wait_to_start.return_value = False
    return SimpleNamespace(answer_list=True,max_words=0,_perpetual_active=True,
                           _answer_controls=keys,tesseract_cmd=None)


@pytest.mark.parametrize("error",[asyncio.InvalidStateError("invalid state"),
                                  ios.NativeConnectionLost("stream stopped")])
@pytest.mark.parametrize("pause",[True,False])
def test_worker_shutdown_and_reconnect(monkeypatch,error,pause):
    args = settings()
    keys = args._answer_controls
    stop = Event()
    def end_stream():
        stop.set()
        raise ios.StopRequested
    native = Mock()
    native.capture.side_effect = end_stream
    sessions = []
    async def session(args):
        sessions.append(args._perpetual_active)
        if len(sessions)==1:
            mode.play(native,args,stop,keys,[{"level":2094}])
            assert args._perpetual_active
            keys.f12_pressed.return_value = pause
            raise error
        assert args._verify_resume is (not pause)
    monkeypatch.setattr(ios,"run_session",session)
    clock = iter([0,1,6])
    monkeypatch.setattr(ios,"time",SimpleNamespace(monotonic=lambda:next(clock),sleep=lambda _:None))
    ios._connection_loop(args)
    assert sessions==[True,not pause]


@pytest.mark.parametrize("signal",[ios.StopRequested,ios.PauseRequested])
def test_user_stop_cancels_resume(signal):
    args = settings()
    args._verify_resume = True
    keys = args._answer_controls
    keys.guard.side_effect = signal
    keys.stopped.return_value = signal is ios.StopRequested
    native = Mock()
    mode.play(native,args,Event(),keys,[{"level":2094}])
    assert not args._perpetual_active
    native.capture.assert_not_called()


def test_unknown_screen_waits_then_rechecks_before_input(monkeypatch):
    args = settings()
    args._verify_resume = True
    stop = Event()
    frame = Image.new("RGB",(20,30))
    native = Mock()
    native.capture.side_effect = [frame,frame,ios.StopRequested()]
    check = Mock(side_effect=[None,"Wordscapes home screen"])
    monkeypatch.setattr(startup,"game_screen_ready",check)
    monkeypatch.setattr(stop,"wait",Mock())
    mode.play(native,args,stop,args._answer_controls,[{"level":2094}])
    stop.wait.assert_called_once()
    assert native.capture.call_count==3 and not args._verify_resume
    args._answer_controls.wait_to_start.assert_not_called()
    native.tap.assert_not_called()
    native.swipe_points.assert_not_called()


def test_recorded_2094_transition_waits_for_verified_home(monkeypatch):
    from wordscaper.solver.answer_bank import load_answer_bank
    def read(key,index):
        if not os.getenv(key):
            pytest.skip("Supply 2094 and 1622 home recordings")
        with ZipFile(os.environ[key]) as z:
            row = json.loads(z.read("session.json"))["frames"][index]
            with z.open(row["path"]) as f:
                return Image.open(f).convert("RGB")
    transition = read("WORDSCAPER_2094_ZIP",-1)
    home = read("WORDSCAPER_1622_HOME_ZIP",0)
    native = Mock()
    native.capture.side_effect = [transition,home]
    stop = Event()
    monkeypatch.setattr(stop,"wait",Mock())
    mode._resume_ready(native,stop,settings()._answer_controls,
                       load_answer_bank("data/wordscapes_answers.json"),2094,None,None)
    assert native.capture.call_count==2
    native.tap.assert_not_called()
