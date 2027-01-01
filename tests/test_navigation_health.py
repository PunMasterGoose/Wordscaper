import json
import os
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
from PIL import Image

from phonebotcore.lab.session import record_session
from wordscaper.device import answer_list as mode
from wordscaper.vision.wheel import _slot_boxes


def test_slow_only_throttles_optional_scans_and_refresh_is_bounded():
    health = mode.NavigationHealth()
    args = SimpleNamespace(max_words=0)
    for now in (0,1):
        health.observe(args,.03,now,now)
        assert health.allow_popup(now)
    health.observe(args,.25,10,10)
    assert health.allow_popup(10) and not health.allow_popup(11)
    assert health.allow_popup(15)
    health.observe(args,.25,20,20)
    with pytest.raises(mode.ui.NativeConnectionLost):
        health.observe(args,.25,30,30)
    again = mode.NavigationHealth()
    for t in (40,50,60):
        again.observe(args,.25,t,t)
    again.observe(args,.04,61,61)
    assert again.samples==0 and again.allow_popup(61)


def test_ocr_retry_uses_new_capture_and_retains_trace(monkeypatch):
    stop = Event()
    args = SimpleNamespace(_perpetual_active=True,max_words=0,tesseract_cmd=None,
                           _launch_recording=Mock())
    native = Mock()
    native.capture.side_effect = [Image.new("RGB",(10,10)),mode.StopRequested()]
    monkeypatch.setattr(mode.ui,"detect_star_rush_timeout",
                        Mock(side_effect=RuntimeError("Tesseract process timeout")))
    mode.play(native,args,stop,Mock(),[{"level":1702}])
    assert native.capture.call_count==2
    event = args._launch_recording.recorder.event.call_args
    assert event.args==("ocr_timeout",) and "Traceback" in event.kwargs["traceback"]
    native.tap.assert_not_called()


def test_crash_has_trace_in_session_zip(tmp_path):
    with pytest.raises(RuntimeError,match="unexpected"):
        with record_session(None,tmp_path):
            raise RuntimeError("unexpected")
    with ZipFile(next(tmp_path.glob("*.zip"))) as archive:
        events = [json.loads(row) for row in archive.read("events.jsonl").splitlines()]
    error = next(e for e in events if e["event"]=="exception")
    assert error["message"]=="unexpected"
    assert "test_crash_has_trace_in_session_zip" in error["traceback"]


def test_1702_post_tap_skips_label_ocr_on_board_only(monkeypatch):
    path = os.getenv("WORDSCAPER_1702_ZIP")
    if not path:
        pytest.skip("Supply the 073327 recording")
    with ZipFile(path) as archive:
        def read(row):
            with archive.open(row["path"]) as stream:
                return Image.open(stream).convert("RGB")
        first,home,board,last = map(read,json.loads(archive.read("session.json"))["frames"][-4:])
    assert not _slot_boxes(mode.ui.pil_to_bgr(home),7)
    button = mode.ui.detect_level_button(mode.ui.pil_to_bgr(first))
    assert button.level==1702
    native = Mock()
    native.capture.side_effect = [home,last]
    native.capture_fresh.side_effect = [board,None]
    detector = Mock(side_effect=[button])
    monkeypatch.setattr(mode.ui,"detect_level_button",detector)
    _,level = mode.ui.open_level_if_visible(native,first,guard=lambda:None,
                                           button=button,slot_count=7)
    assert level==1702 and detector.call_count==1
    native.tap.assert_called_once()
