from types import SimpleNamespace
import sqlite3
from unittest.mock import Mock

import pytest
from PIL import Image

from wordscaper.device.reliability import Session
from wordscaper.device.supervisor import (History, Supervisor, Phase, EntranceBlocked,
                                           ConflictingBoard, consensus)
from wordscaper.device import runner
from wordscaper.vision.level_button import LevelButton
from test_numbered_queue import puzzle


def controller():
    return Supervisor(Mock(slow=set(),dropped=0))


@pytest.fixture
def batch(puzzle,monkeypatch):
    control = controller()
    original = Session.board
    def board(session,*args):
        session.supervisor = control
        return original(session,*args)
    monkeypatch.setattr(Session,"board",board)
    state,step,native,frame,*_ = puzzle
    frame.info["native_frame_id"] = 10
    return control,state,step,native,frame


def test_batch_rechecks_delayed_two_letter_preview_and_retries_last(batch):
    control,state,step,native,frame = batch
    assert step(481)
    native.last_preview_text = "RE"
    native.swipe_points.return_value = "mismatch"
    assert step(481)
    assert state.delayed_after == 10
    assert step(481) is None
    frame.info["native_frame_id"] = 11
    native.swipe_points.return_value = "match"
    for i in range(5):
        assert step(481)
    assert [c.kwargs["target"] for c in native.swipe_points.call_args_list] == [
        "REEKED","DEER","REED","REEK","EEK","RED","DEER"]
    assert control.phase==Phase.RETRY
    assert not native.swipe_points.call_args.kwargs["fast"]
    assert state.record.attempts["DEER"]==2
    assert not state.record.confirmed
    assert step(481) is False
    assert control.phase==Phase.CROSS


def test_unknown_is_bounded_even_with_missing_preview(batch):
    control,state,step,native,frame = batch
    native.swipe_points.return_value = "unknown"
    for i in range(9):
        assert step(481)
    assert step(481) is False
    assert not state.record.confirmed
    assert max(state.record.attempts.values())==2


def test_retry_needs_uncached_wheel(batch,monkeypatch):
    from wordscaper.device import numbered_queue
    control,state,step,native,frame = batch
    native.swipe_points.return_value = "unknown"
    for i in range(6):
        assert step(481)
    monkeypatch.setattr(numbered_queue,"detect_wheel_letters",lambda *a,**k:[])
    assert step(481) is False
    assert native.swipe_points.call_count == 6


def test_history_and_resume(tmp_path):
    history = History(tmp_path)
    c = Supervisor(history)
    s = Session(supervisor=c)
    wheel = [SimpleNamespace(letter=x,center=(10,20)) for x in "ART"]
    rec = s.board(1,"ART",["ART","TAR"])
    c.bind(1,wheel,rec)
    for _ in range(2):
        c.sent("ART","mismatch",[(1,2)],1,False)
    c.clear(1)
    c.clear(1)
    assert len(c.cleared)==1
    with pytest.raises(ConflictingBoard):
        s.board(3,"ART",["ART","TAR"])
    c.opening(2)
    assert c.permits(2) and not c.permits(3)
    history.close()
    assert "Navigation" in (tmp_path/"live.html").read_text()
    with sqlite3.connect(tmp_path/"levels.sqlite3") as db:
        assert db.execute("SELECT count(*) FROM events WHERE kind='mismatch'").fetchone()==(2,)
    another = History(tmp_path)
    another.close()
    assert (1,"ART") in another.slow


def test_recovery_budgets_and_monitor(monkeypatch):
    c = controller()
    assert [n for n in (5,10,20,30,45,60,60,90,120,180) if c.escalate(n)]==[60,90,120,180]
    c.enter(Phase.WATCH)
    frame = Image.new("RGB",(720,1561))
    frame.info["native_frame_id"]=1
    newer = frame.copy()
    native = Mock()
    native.capture_fresh.return_value = newer
    from wordscaper.vision import startup
    read = Mock(return_value="Level 538 puzzle")
    monkeypatch.setattr(startup,"game_screen_ready",read)
    assert consensus(native,frame,None,lambda:None) is None
    newer.info["native_frame_id"]=2
    read.side_effect=["home","puzzle","puzzle","puzzle"]
    assert not c.wake(consensus(native,frame,None,lambda:None))
    assert c.wake(consensus(native,frame,None,lambda:None))
    assert not c.wake("puzzle")
    native.tap.assert_not_called()
    native.swipe_points.assert_not_called()


def test_entrance_requires_expected_stationary_new_frame(monkeypatch):
    c = controller()
    c.clear(510)
    s = Session(supervisor=c)
    retry = runner.LevelOpenRetry(s)
    frame = Image.new("RGB",(720,1561))
    frame.info["native_frame_id"]=10
    native = Mock()
    native.capture_fresh.return_value=frame
    button = LevelButton(511,(189,1049,342,88))
    with pytest.raises(ValueError):
        runner.open_level_if_visible(native,frame,guard=lambda:None,button=button,retry_state=retry)
    with pytest.raises(ValueError):
        runner.open_level_if_visible(native,frame,guard=lambda:None,
            button=LevelButton(512,button.bounds),retry_state=retry)
    s.stalled_entrance=511
    s.entrance_retry_sent=True
    with pytest.raises(EntranceBlocked):
        retry.profile(button,native)
    native.tap.assert_not_called()


def test_exact_cell_cache_includes_pixels_shape_mode_and_executable(monkeypatch):
    from wordscaper.vision import filled
    run = Mock(return_value=dict(text=["G"],conf=[90]))
    monkeypatch.setattr(filled.pytesseract,"image_to_data",run)
    read = filled._cell_votes
    read.cache_clear()
    for args in [("t",(2,2),b"1234",10)]*2 + [
            ("t",(2,2),b"1235",10),("t",(1,4),b"1234",10),
            ("t",(2,2),b"1234",13),("t2",(2,2),b"1234",10)]:
        assert read(*args)==(("G",90),)
    assert run.call_count==5
    read.cache_clear()


def test_manual_pause_does_not_reconnect_or_resume(tmp_path,monkeypatch):
    from threading import Event
    controls = Mock()
    controls.wait_to_start.side_effect=[True,False]
    controls.guard.side_effect = runner.PauseRequested
    dictionary=tmp_path/"words.txt"
    dictionary.write_text("CAT\n")
    args=SimpleNamespace(dictionary=dictionary,max_words=0,answer_bank=None,
                         tesseract_cmd=None,_control=controller())
    native=Mock()
    native.capture.side_effect=runner.PauseRequested
    monkeypatch.setattr(runner,"DIAGNOSTICS",tmp_path)
    runner.run_interactive(native,args,Event(),controls=controls)
    assert not args._perpetual_active and args._control.phase == Phase.PAUSED
    native.tap.assert_not_called()
    native.swipe_points.assert_not_called()


def test_performance_windows_do_not_accumulate(monkeypatch):
    now = [0]
    monkeypatch.setattr("wordscaper.device.supervisor.time.process_time",lambda:now[0]/2)
    control = Supervisor(Mock(slow=set(),dropped=0),clock=lambda:now[0])
    control.inputs = 60
    control.sample_replays = 4
    now[0] = 60
    control.log()
    assert control.performance=={"Swipes/min":60,"Recovery swipes/min":4,"Bot CPU cores":.5}
    control.inputs += 23
    now[0] = 120
    control.log()
    assert control.performance["Swipes/min"]==23
    assert control.performance["Recovery swipes/min"]==0
