import json
import os
import zipfile
from unittest.mock import Mock, patch
from threading import Event
from types import SimpleNamespace

import pytest
from PIL import Image
from test_selection_preview import example
from wordscaper.device import answer_list as mode
from wordscaper.device.native_ios import NativeIOS, PauseRequested
from wordscaper.solver.answer_bank import load_answer_bank


def device():
    d = NativeIOS(None,None,None,("down","move","up"))
    d.send = Mock()
    return d


def test_only_match_removes_and_quiet_replay():
    q = mode.Checklist(("SNIP","SPIN"))
    q.finish("unknown")
    q.finish("mismatch")
    assert list(q.pending)==["SNIP","SPIN"]
    q.finish("match")
    q.finish("match")
    a = Image.new("RGB",(200,400),"white")
    b = Image.new("RGB",a.size,"black")
    assert not q.ready(a,0)
    assert not q.ready(b,9)
    assert not q.ready(b,18.99)
    assert q.ready(b,19) and q.careful
    assert list(q.pending)==["SNIP","SPIN"]


def test_no_lift_for_partial_wrong_or_stale_text():
    before,wheel,frame = example()
    d = device()
    seen = []
    def fresh(last,timeout):
        assert d.send.call_args.args[1]=="move"
        seen.append(1)
        return [frame("BRASS",1),frame("BRAS",2),frame("BASS",3),frame("BASS",4),frame("BRASS",5)][len(seen)-1]
    d.capture_fresh = fresh
    with patch("wordscaper.device.native_ios.time.sleep"):
        assert d.swipe_points(before,[g.center for g in wheel],target="BRASS",wheel=wheel,
                              require_preview=True)=="match"
    assert len(seen)==5 and d.send.call_args.args[1]=="up"


def test_timeout_retraces_and_interrupt_releases():
    before,wheel,_ = example()
    d = device()
    d.capture_fresh = Mock(return_value=None)
    with patch("wordscaper.device.native_ios.time.sleep"),patch(
            "wordscaper.device.native_ios.time.monotonic",side_effect=range(100)):
        assert d.swipe_points(before,[g.center for g in wheel],target="BRASS",wheel=wheel,
                              require_preview=True)=="unknown"
    assert d.send.call_args.args==(d.send.call_args_list[0].args[0],"up")
    d.capture_fresh.side_effect = PauseRequested()
    with patch("wordscaper.device.native_ios.time.sleep"),pytest.raises(PauseRequested):
        d.swipe_points(before,[g.center for g in wheel],target="BRASS",wheel=wheel,require_preview=True)
    assert d.send.call_args.args[1]=="up"


def test_recorded_nice_and_618_key():
    path = os.getenv("WORDSCAPER_LIST_ZIP")
    if not path:
        pytest.skip("Set WORDSCAPER_LIST_ZIP to the 062751 session")
    with zipfile.ZipFile(path) as z:
        records = json.loads(z.read("session.json"))["frames"]
        def read(i):
            with z.open(records[i]["path"]) as file:
                frame = Image.open(file).convert("RGB")
            frame.info.update(records[i])
            return frame
        before = read(56)
        frames = [read(i) for i in (57,58,59)]
    bank = load_answer_bank("data/wordscapes_answers.json")
    level,wheel,words = mode.identify(before,mode.ui.pil_to_bgr(before),bank,618,None,None)
    assert level==618 and {"SIN","SCENIC","NICE"}<=set(words)
    d = device()
    def fresh(last,timeout):
        assert d.send.call_args.args[1]=="move"
        return frames.pop(0)
    d.capture_fresh = fresh
    with patch("wordscaper.device.native_ios.time.sleep"),patch(
            "wordscaper.device.native_ios.time.monotonic",side_effect=[0,.1,4.1,9,9.1]):
        result = d.swipe_points(before,mode.ui.build_wheel_path("NICE",wheel),
                               wheel=wheel,target="NICE",require_preview=True)
    assert result=="match" and not frames and d.send.call_args.args[1]=="up"


def test_list_loop_no_grid_or_navigation_between_words(monkeypatch):
    before,wheel,_ = example()
    newer = before.copy()
    newer.info["native_frame_id"]=2
    native,keys,stop = Mock(),Mock(),Event()
    keys.wait_to_start.side_effect = [True,False]
    native.capture.return_value = before
    native.capture_fresh.return_value = newer
    native.swipe_points.side_effect = ["unknown","match","match"]
    for name in ["detect_star_rush_timeout","prize_dash_panel","detect_circled_close",
                 "detect_level_button","completion_level"]:
        monkeypatch.setattr(mode.ui,name,Mock(return_value=None))
    monkeypatch.setattr(mode,"identify",lambda *a:(42,wheel,("BRASS","BASS")))
    monkeypatch.setattr(mode.ui,"_same_play_surface",lambda *a:True)
    args = SimpleNamespace(max_words=2,tesseract_cmd=None)
    with patch("wordscaper.device.answer_list.time.sleep"):
        mode.play(native,args,stop,keys,[{}])
    calls = native.swipe_points.call_args_list
    assert [c.kwargs["target"] for c in calls]==["BRASS","BASS","BRASS"]
    assert all(c.kwargs["require_preview"] for c in calls)
    assert calls[1].kwargs["waypoint_hold"]==calls[0].kwargs["waypoint_hold"]
    assert calls[0].kwargs["duration"] < .6
    assert calls[2].kwargs["waypoint_hold"]>calls[0].kwargs["waypoint_hold"]
    mode.ui.detect_level_button.assert_called_once()
    mode.ui.completion_level.assert_called_once()


def test_transient_wheel_animation_skips_navigation(monkeypatch):
    before,wheel,_ = example()
    newer = before.copy()
    newer.info["native_frame_id"] = 2
    native,keys,stop = Mock(),Mock(),Event()
    keys.wait_to_start.side_effect = [True,False]
    native.capture.return_value = before
    native.capture_fresh.return_value = newer
    native.swipe_points.return_value = "match"
    for name in ["detect_star_rush_timeout","prize_dash_panel","detect_circled_close",
                 "detect_level_button","completion_level"]:
        monkeypatch.setattr(mode.ui,name,Mock(return_value=None))
    monkeypatch.setattr(mode,"identify",lambda *a:(42,wheel,("BRASS","BASS")))
    # Two checks per input, with one transient disturbed wheel in between.
    surface = Mock(side_effect=[True,True,False,True,True])
    monkeypatch.setattr(mode.ui,"_same_play_surface",surface)
    with patch("wordscaper.device.answer_list.time.sleep"):
        mode.play(native,SimpleNamespace(max_words=2,tesseract_cmd=None),stop,keys,[{}])
    assert native.swipe_points.call_count==2
    assert surface.call_count==5
    mode.ui.detect_level_button.assert_called_once()
    assert mode.ui.detect_circled_close.call_count==3
