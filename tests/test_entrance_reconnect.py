"""Bounded retry after three confirmed contacts leave a level button visible."""
from unittest.mock import Mock

import pytest
from PIL import Image

from wordscaper.device import runner
from wordscaper.device.reliability import Session
from wordscaper.vision.level_button import LevelButton


def screen(number):
    image = Image.new("RGB", (720,1561))
    image.info["native_frame_id"] = number
    return image


button = LevelButton(511,(189,1049,342,88))


def test_native_restart_budget_survives_new_runner(monkeypatch, tmp_path):
    monkeypatch.setattr(runner, "DIAGNOSTICS", tmp_path)
    session = Session()
    state = runner.LevelOpenRetry(session)
    native = Mock(supports_held_tap=True)
    with pytest.raises(runner.NativeConnectionLost, match="511"):
        for i in range(3):
            state.failed(screen(i), *state.profile(button,native))
    assert session.stalled_entrance == 511
    assert not session.entrance_retry_sent
    state = runner.LevelOpenRetry(session)
    monkeypatch.setattr(runner, "detect_level_button", lambda *a, **kw: button)
    times = iter([0, 9])
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(times))
    native.capture_fresh.return_value = screen(2)
    with pytest.raises(runner.PauseRequested):
        runner.open_level_if_visible(native,screen(1),guard=lambda:None,
                                     button=button,retry_state=state)
    assert session.entrance_retry_sent
    assert native.tap.call_args.args[1] == (298,1093)
    state = runner.LevelOpenRetry(session)
    with pytest.raises(runner.PauseRequested):
        state.profile(button,native)
    native.tap.assert_called_once()
    assert state.profile(LevelButton(512,button.bounds),native) == (button.center,{})


@pytest.mark.parametrize("frame_id,level,x", [(1,511,189),(2,512,189),(2,511,229)])
def test_restart_requires_fresh_stationary_same_button(monkeypatch,frame_id,level,x):
    session = Session(stalled_entrance=511)
    native = Mock()
    native.capture_fresh.return_value = screen(frame_id)
    monkeypatch.setattr(runner,"detect_level_button",
                        lambda *a,**kw:LevelButton(level,(x,1049,342,88)))
    with pytest.raises(ValueError):
        runner.open_level_if_visible(native,screen(1),guard=lambda:None,button=button,
                                     retry_state=runner.LevelOpenRetry(session))
    native.tap.assert_not_called()
    assert not session.entrance_retry_sent


def test_retry_consumed_before_uncertain_delivery(monkeypatch):
    session = Session(stalled_entrance=511)
    native = Mock()
    native.capture_fresh.return_value = screen(6)
    native.tap.side_effect = runner.NativeConnectionLost("lost acknowledgement")
    monkeypatch.setattr(runner,"detect_level_button",lambda *a,**kw:button)
    with pytest.raises(runner.NativeConnectionLost):
        runner.open_level_if_visible(native,screen(5),guard=lambda:None,button=button,
                                     retry_state=runner.LevelOpenRetry(session))
    assert session.entrance_retry_sent
