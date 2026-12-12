from types import SimpleNamespace

import pytest

from wordscaper.device.native_ios import NativeIOS


def make_native(events, monkeypatch):
    native = object.__new__(NativeIOS)
    native.start_event = "touch-start"
    native.move_event = "touch-move"
    native.end_event = "touch-end"

    def send(point, event):
        events.append(("send", event, point))

    native.send = send
    monkeypatch.setattr(
        "wordscaper.device.native_ios.time.sleep",
        lambda duration: events.append(("sleep", duration)),
    )
    return native


def test_word_swipe_holds_and_republishes_first_letter_before_drag(monkeypatch):
    events = []
    native = make_native(events, monkeypatch)
    frame = SimpleNamespace(size=(720, 1561))
    first = (504, 1183)
    points = [first, (219, 1183), (270, 1352), (448, 1351), (359, 1075)]

    native.swipe_points(frame, points, duration=0.30)

    assert events[0] == ("send", "touch-start", (first[0] / 720, first[1] / 1561))
    assert events[1] == ("sleep", pytest.approx(0.07))
    assert events[2] == ("send", "touch-move", (first[0] / 720, first[1] / 1561))
    assert events[3] == ("sleep", pytest.approx(0.07))
    # Only after the 140 ms initial contact does the path leave the first glyph.
    assert events[4][0:2] == ("send", "touch-move")
    assert events[4][2] != (first[0] / 720, first[1] / 1561)
    assert events[-2][0:2] == ("send", "touch-end")


def test_word_swipe_releases_touch_when_paused_during_initial_hold(monkeypatch):
    events = []
    native = make_native(events, monkeypatch)
    frame = SimpleNamespace(size=(720, 1561))
    guard_calls = 0

    def guard():
        nonlocal guard_calls
        guard_calls += 1
        if guard_calls == 2:
            raise RuntimeError("pause requested")

    with pytest.raises(RuntimeError, match="pause requested"):
        native.swipe_points(frame, [(100, 100), (200, 200)], guard=guard)

    assert events[0][0:2] == ("send", "touch-start")
    assert events[-1][0:2] == ("send", "touch-end")
