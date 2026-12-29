"""Queue behavior with simulated native input and independent wheel evidence."""
import math
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image, ImageDraw
import pytest

from wordscaper.device import numbered_queue as queue
from wordscaper.device.reliability import Session
from wordscaper.device.runner import build_wheel_path
from wordscaper.vision.observation import FrameObservation


@pytest.fixture
def puzzle(monkeypatch):
    frame = Image.new("RGB", (720, 1561), "black")
    ImageDraw.Draw(frame).rectangle((290, 130, 440, 145), fill="white")
    wheel = [SimpleNamespace(letter=letter, center=(
        round(360+160*math.cos(i*math.pi/3)), round(1120+160*math.sin(i*math.pi/3))))
        for i, letter in enumerate("DEEEKR")]
    words = ["DEER", "EEK", "RED", "REED", "REEK", "REEKED"]
    entries = [dict(level=481, wheel="DEEEKR", answers=words)]
    monkeypatch.setattr(queue, "red_numbered_level", lambda *a: 481)
    monkeypatch.setattr(queue, "detect_wheel_letters", lambda *a, **k: wheel)
    native = Mock()
    native.swipe_points.return_value = "match"
    native.capture_fresh.side_effect = lambda *a, **k: frame.copy()
    times = iter(range(500))
    monkeypatch.setattr(queue, "time", SimpleNamespace(monotonic=lambda: next(times), sleep=lambda x: None))
    state = queue.NumberedQueue()
    session = Session()
    def step(opened=None):
        return state.step(native, FrameObservation(frame, np.asarray), entries, session,
                          opened, None, None, guard=lambda: None, to_bgr=np.asarray,
                          same_surface=lambda a,b,*args: np.array_equal(a[930:],b[930:]),
                          build_path=build_wheel_path)
    return state, step, native, frame, entries, wheel


def test_one_pass_survives_color_changes_without_crediting_previews(puzzle):
    state, step, native, frame, entries, wheel = puzzle
    for i in range(6):
        assert step()
        ImageDraw.Draw(frame).rectangle((80,300,160+i*60,380),fill=(214,0,121))
    assert step() is False and state.deferred
    assert [call.kwargs["target"] for call in native.swipe_points.call_args_list] == [
        "REEKED", "DEER", "REED", "REEK", "EEK", "RED"]
    assert len(set(native.swipe_points.call_args_list[0].args[1])) == 6
    assert not state.record.confirmed
    assert state.record.attempts == dict.fromkeys(entries[0]["answers"], 1)


@pytest.mark.parametrize("reason", ["ambiguous", "partial", "wrong_level", "stale", "overlay"])
def test_no_input_without_exact_live_evidence(puzzle, reason):
    state, step, native, frame, entries, wheel = puzzle
    if reason == "ambiguous":
        entries.append(dict(level=481, wheel="DEEEKR", answers=["DEER"]))
    if reason == "partial":
        wheel.pop()
    if reason == "stale":
        native.capture_fresh.side_effect = lambda *a, **kw: None
    if reason == "overlay":
        native.capture_fresh.side_effect = lambda *a, **kw: Image.new("RGB",frame.size,"white")
    assert not step(482 if reason == "wrong_level" else 481)
    native.swipe_points.assert_not_called()


def test_changed_heading_pauses_then_resumes(puzzle, monkeypatch):
    state, step, native, frame, entries, wheel = puzzle
    assert step()
    original = frame.copy()
    frame.paste("black", (290,130,441,146))
    monkeypatch.setattr(queue, "red_numbered_level", lambda *a: 433)
    assert step(481) is None
    assert native.swipe_points.call_count == 1
    frame.paste(original)
    assert step(481)
    assert native.swipe_points.call_args.kwargs["target"] == "DEER"


def test_mismatch_stops_queue_and_preserves_attempt(puzzle):
    state, step, native, *_ = puzzle
    native.swipe_points.return_value = "mismatch"
    assert step()
    assert not step()
    assert state.deferred and state.record.status("REEKED") == "retry required"
    native.swipe_points.assert_called_once()


@pytest.mark.parametrize("v2",[False, True])
def test_router_sends_full_queue_then_handles_result_without_grid(puzzle, monkeypatch, tmp_path, v2):
    from threading import Event
    from wordscaper.device import runner

    _, _, native, frame, entries, _ = puzzle
    stop = Event()
    controls = Mock()
    controls.stopped.return_value = False
    controls.wait_to_start.side_effect = [True, False]
    result = Image.new("RGB", frame.size, "white")
    def capture():
        if native.capture.call_count > 7:
            stop.set()
        return result if native.swipe_points.call_count >= 6 else frame
    native.capture.side_effect = capture
    def advance(device, level, **kw):
        stop.set()
        assert level == 481
    dictionary = tmp_path / "dict.txt"
    dictionary.write_text("EEK\nRED\n")
    args = SimpleNamespace(dictionary=dictionary, answer_bank=None, max_words=0,
                           max_solutions=25, tesseract_cmd=None)
    if v2:
        from wordscaper.device.supervisor import Supervisor
        args._control = Supervisor(Mock(slow=set(),dropped=0))
    grid = Mock(side_effect=AssertionError("unexpected grid detection"))
    for name, value in {
        "DIAGNOSTICS": tmp_path, "load_answer_bank": lambda path: entries,
        "_same_play_surface": lambda a,b,*args: np.array_equal(a[930:],b[930:]),
        "detect_star_rush_timeout": lambda *a: None, "prize_dash_panel": lambda f: None,
        "detect_circled_close": lambda f: None, "level_screen_geometry_hint": lambda a: False,
        "special_screen_hints": lambda f: (False,False), "red_boxes": grid, "red_layout": grid,
        "completion_level": lambda f, cmd: 481 if f is result else None,
        "skip_completion": advance, "wait_for_recovery": lambda *a: None,
    }.items():
        monkeypatch.setattr(runner, name, value)
    runner.run_interactive(native, args, stop, controls=controls)
    assert native.capture.call_count == 7
    assert native.swipe_points.call_count == 6
    grid.assert_not_called()
    if v2:
        assert args._control.cleared == {481}
        assert args._control.expected == 482


def test_verified_opening_never_needs_a_grid(puzzle, monkeypatch):
    state, step, native, *_ = puzzle
    monkeypatch.setattr(queue, "resume_priority", Mock(side_effect=AssertionError("grid")))
    assert step(481)
    assert native.swipe_points.call_args.kwargs["target"] == "REEKED"


def test_manual_resume_can_reorder_but_never_drop_an_answer(puzzle, monkeypatch):
    state, step, native, *_ = puzzle
    monkeypatch.setattr(queue, "resume_priority", lambda *a: {"EEK", "RED"})
    for _ in range(6):
        assert step()
    assert [c.kwargs["target"] for c in native.swipe_points.call_args_list] == [
        "EEK", "RED", "REEKED", "DEER", "REED", "REEK"]


def test_missing_resume_geometry_still_submits(puzzle, monkeypatch):
    state, step, native, *_ = puzzle
    monkeypatch.setattr(queue, "unfamiliar_catalog_layout", Mock(side_effect=ValueError("no grid")))
    assert step()
    assert native.swipe_points.call_args.kwargs["target"] == "REEKED"


def test_verified_opening_and_wheel_survive_noise(puzzle, monkeypatch):
    state, step, native, frame, entries, wheel = puzzle
    monkeypatch.setattr(queue, "red_numbered_level", lambda *a: 431)
    frame.info["native_frame_interval"] = .31
    assert step(481)
    assert state.level == 481
    assert native.capture_fresh.call_args_list[0].kwargs["timeout"] == pytest.approx(.93)


def test_conflicting_valid_wheels_block_swipe(puzzle, monkeypatch):
    state, step, native, frame, entries, wheel = puzzle
    entries.append(dict(level=431, wheel="DEEEKR", answers=["EEK"]))
    monkeypatch.setattr(queue, "red_numbered_level", lambda *a: 431)
    assert not step(481)
    native.swipe_points.assert_not_called()


def test_pastel_header_tolerates_brightness_but_not_changed_digits():
    def heading(brightness, number):
        frame = Image.new("RGB", (720,1561), (230,215,226))
        draw = ImageDraw.Draw(frame)
        for x in range(283,394,20):
            draw.rectangle((x,122,x+12,152),fill=(110,110,110))
            draw.rectangle((x+2,123,x+9,149),fill=(brightness,)*3)
        draw.rectangle((number,122,number+12,152),fill=(112,112,112))
        return frame
    base = heading(251,420)
    assert queue.numbered_header_matches(base,heading(242,420))
    assert not queue.numbered_header_matches(base,heading(251,440))


def test_watchdog_uses_last_submission_not_queue_start(puzzle, monkeypatch, tmp_path):
    """A slow pass followed by failed preflights still gets a bounded fallback."""
    from threading import Event
    import time
    from wordscaper.device import runner

    _, _, native, frame, entries, _ = puzzle
    clock = [0]
    stop = Event()
    controls = Mock()
    controls.wait_to_start.side_effect = [True, False]
    native.capture.return_value = frame
    dictionary = tmp_path / "dict.txt"
    dictionary.write_text("RED\nEEK\n")
    args = SimpleNamespace(dictionary=dictionary, answer_bank=None, max_words=0,
                           tesseract_cmd=None, max_solutions=25)
    def step(*a, **kwargs):
        clock[0] += 66 if clock[0] < 198 else 7
        if clock[0] <= 198:
            return True
        if clock[0] == 205:
            return None
        raise ValueError("handoff")
    def wait(*args):
        stop.set()
    for name, value in {
        "DIAGNOSTICS": tmp_path, "load_answer_bank": lambda path: entries,
        "time": SimpleNamespace(monotonic=lambda: clock[0], perf_counter=time.perf_counter),
        "detect_star_rush_timeout": lambda *a: None, "prize_dash_panel": lambda f: None,
        "detect_circled_close": lambda f: None, "level_screen_geometry_hint": lambda a: False,
        "special_screen_hints": lambda f: (False,False), "wait_for_recovery": wait,
    }.items():
        monkeypatch.setattr(runner, name, value)
    monkeypatch.setattr(queue.NumberedQueue, "step", step)
    runner.run_interactive(native, args, stop, controls=controls)
    assert clock[0] == 212
    assert args._word_session.stage == 10


def delayed_preview(puzzle):
    state, step, native, frame, entries, wheel = puzzle
    frame.info["native_frame_id"] = 10
    assert step(481)
    frame.info["native_frame_id"] = 11
    native.last_preview_text = "REE"
    native.swipe_points.return_value = "mismatch"
    assert step(481)
    assert state.delayed_after == 11
    assert not state.deferred and not state.record.confirmed
    native.swipe_points.return_value = "match"
    return state, step, native, frame


def test_delayed_previous_word_requires_later_frame_and_live_catalog(puzzle):
    state, step, native, frame = delayed_preview(puzzle)
    assert step(481) is None
    assert native.swipe_points.call_count == 2
    frame.info["native_frame_id"] = 12
    assert step(481)
    assert native.swipe_points.call_args.kwargs["target"] == "REED"
    assert state.record.status("DEER") == "retry required"
    assert not state.record.confirmed


@pytest.mark.parametrize("change", ["heading", "wheel", "bank"])
def test_delayed_previous_word_cannot_bypass_changed_evidence(puzzle, monkeypatch, change):
    state, step, native, frame = delayed_preview(puzzle)
    frame.info["native_frame_id"] = 12
    if change == "heading":
        monkeypatch.setattr(queue, "red_numbered_level", lambda *a: 482)
    if change == "wheel":
        monkeypatch.setattr(queue, "detect_wheel_letters", lambda *a, **kw: [])
    if change == "bank":
        puzzle[4].append(dict(level=481,wheel="DEEEKR",answers=["EEK"]))
    assert step(481) is None
    assert step(481) is None
    assert step(481) is False
    assert state.deferred and native.swipe_points.call_count == 2


def test_partial_layout_can_only_prioritize_crossing_matches(monkeypatch):
    layout = SimpleNamespace(tiles={1:SimpleNamespace(filled=True)},
                             slots=[SimpleNamespace(length=4)])
    monkeypatch.setattr(queue, "unfamiliar_catalog_layout", lambda frame: layout)
    scan = SimpleNamespace(completed=["FORE","GRIEF"], primary=[
        SimpleNamespace(word="OGRE",pattern="O___"),
        SimpleNamespace(word="FIRE",pattern="____")])
    monkeypatch.setattr(queue,"scan_red_candidates",lambda *a,**kw:scan)
    answers = {"OGRE","FORE","FIRE","GRIEF"}
    assert queue.resume_priority(None,[],answers,None,{"level":538}) == {"OGRE"}
    scan.completed = ["FORE"]
    assert not queue.resume_priority(None,[],answers,None,{"level":538})
