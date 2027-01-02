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
    native.swipe_points.return_value = "submitted"
    for name in ["detect_star_rush_timeout","prize_dash_panel","detect_circled_close",
                 "detect_level_button","completion_level"]:
        monkeypatch.setattr(mode.ui,name,Mock(return_value=None))
    monkeypatch.setattr(mode,"identify",lambda *a:(42,wheel,("BRASS","BASS")))
    monkeypatch.setattr(mode.ui,"_same_play_surface",lambda *a:True)
    args = SimpleNamespace(max_words=2,tesseract_cmd=None)
    with patch("wordscaper.device.answer_list.time.sleep"):
        mode.play(native,args,stop,keys,[{}])
    calls = native.swipe_points.call_args_list
    assert [c.kwargs["target"] for c in calls]==["BRASS","BASS"]
    assert [c.kwargs["require_preview"] for c in calls]==[False,False]
    assert calls[1].kwargs["waypoint_hold"]==calls[0].kwargs["waypoint_hold"]
    assert calls[0].kwargs["duration"] < .6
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
    native.swipe_points.return_value = "submitted"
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


def test_key_pass_releases_without_reading_or_claiming_match():
    before,wheel,_ = example()
    d = device()
    d.capture_fresh = Mock(side_effect=AssertionError("unexpected preview"))
    with patch("wordscaper.device.native_ios.time.sleep"),patch(
            "wordscaper.vision.preview.SelectionPreview",side_effect=AssertionError):
        assert mode.submit(d,before,[g.center for g in wheel],wheel,"BRASS",False,lambda:None)=="submitted"
    assert d.send.call_args.args[1]=="up"
    assert d.released_selection is None


def test_three_cached_passes_without_bubble_or_navigation(monkeypatch):
    before,wheel,_ = example()
    newer = before.copy()
    newer.info["native_frame_id"] = 2
    native,keys,stop = Mock(),Mock(),Event()
    keys.wait_to_start.side_effect = [True,False]
    native.capture.return_value = before
    native.capture_fresh.return_value = newer
    native.swipe_points.return_value = "submitted"
    for name in ["detect_star_rush_timeout","prize_dash_panel","detect_circled_close",
                 "detect_level_button","completion_level"]:
        monkeypatch.setattr(mode.ui,name,Mock(return_value=None))
    identify = Mock(return_value=(42,wheel,("BRASS","BASS")))
    monkeypatch.setattr(mode,"identify",identify)
    monkeypatch.setattr(mode.ui,"_same_play_surface",lambda *a:True)
    clock = iter(range(0,1000,5))
    with patch("wordscaper.device.answer_list.time.sleep"),patch(
            "wordscaper.device.answer_list.time.monotonic",side_effect=clock),patch.object(
            mode.ui,"build_wheel_path",wraps=mode.ui.build_wheel_path) as build:
        mode.play(native,SimpleNamespace(max_words=6,tesseract_cmd=None),stop,keys,[{}])
    assert identify.call_count==1 and build.call_count==2
    mode.ui.detect_level_button.assert_called_once()
    mode.ui.completion_level.assert_called_once()
    calls = native.swipe_points.call_args_list
    assert [c.kwargs["target"] for c in calls]==["BRASS","BASS"]*3
    assert all(c.kwargs["key_pass"] and not c.kwargs["require_preview"] for c in calls)
    assert all(c.kwargs["waypoint_hold"]==.02 for c in calls)


@pytest.mark.parametrize("variable,index,count,letters",[
    ("WORDSCAPER_W_ZIP",2,6,"AGGEDW"),
    ("WORDSCAPER_BUBBLES_ZIP",7,7,"RASTDEN"),
])
def test_recorded_slot_paths(variable,index,count,letters):
    path = os.getenv(variable)
    if not path:
        pytest.skip(variable)
    with zipfile.ZipFile(path) as z:
        frames = json.loads(z.read("session.json"))["frames"]
        with z.open(frames[index]["path"]) as file:
            image = mode.ui.pil_to_bgr(Image.open(file).convert("RGB"))
    wheel = mode.read_key_slots(image,count)
    assert sorted(g.letter for g in wheel)==sorted(letters)
    assert mode.complete_wheel(wheel,image)
    assert not mode.read_key_slots(image,13-count)
    assert not mode.read_key_slots(image[:-1],count)
    if count==6:
        path = mode.ui.build_wheel_path("WAGGED",wheel)
        assert len(set(path))==6
        assert path[0][0]<230


def test_popup_or_changed_wheel_blocks_key_pass(monkeypatch):
    before,wheel,_ = example()
    newer = before.copy()
    newer.info["native_frame_id"] = 2
    native,keys,stop = Mock(),Mock(),Event()
    native.capture.side_effect = [before,before,before,mode.StopRequested()]
    native.capture_fresh.return_value = newer
    for name in ["detect_star_rush_timeout","prize_dash_panel","detect_level_button","completion_level"]:
        monkeypatch.setattr(mode.ui,name,Mock(return_value=None))
    monkeypatch.setattr(mode.ui,"detect_circled_close",Mock(side_effect=[None,(30,30)]))
    monkeypatch.setattr(mode,"identify",lambda *a:(42,wheel,("BRASS","BASS")))
    monkeypatch.setattr(mode.ui,"_same_play_surface",Mock(side_effect=[True,False,True,True]))
    mode.play(native,SimpleNamespace(max_words=0,tesseract_cmd=None),stop,keys,[{}])
    native.swipe_points.assert_not_called()


def test_piggy_bank_can_return_after_play(monkeypatch):
    path = os.getenv("WORDSCAPER_PIGGY_ZIP")
    if not path:
        pytest.skip("Set WORDSCAPER_PIGGY_ZIP to the level 774 session")
    with zipfile.ZipFile(path) as z:
        frames = json.loads(z.read("session.json"))["frames"]
        def read(i):
            with z.open(frames[i]["path"]) as file:
                frame = Image.open(file).convert("RGB")
                frame.info.update(frames[i])
                return frame
        first,second,same = map(read,(-3,-2,-1))

    retry = mode.ui.PopupRetryState()
    native = Mock()
    native.capture_fresh.side_effect = [second,same]
    with patch("wordscaper.vision.popups.time.sleep"):
        mode.ui.clear_popups(native,first,guard=lambda:None,retry_state=retry)
        mode.ui.clear_popups(native,same,guard=lambda:None,retry_state=retry)
    native.tap.assert_called_once()
    x,y = native.tap.call_args.args[1]
    assert abs(x-360)<10 and abs(y-1356)<10
    assert retry.blocked[0][0].label=="NO THANKS"

    # Intervening numbered play must re-arm the same dismissal.
    before,wheel,_ = example()
    newer = before.copy()
    newer.info["native_frame_id"] = 2
    keys = Mock()
    keys.wait_to_start.side_effect = [True,False]
    native.capture.return_value = before
    native.capture_fresh.side_effect = [newer,second,same]
    native.swipe_points.return_value = "submitted"
    monkeypatch.setattr(mode.ui,"PopupRetryState",lambda:retry)
    for name in ["detect_star_rush_timeout","prize_dash_panel","detect_circled_close",
                 "detect_level_button","completion_level"]:
        monkeypatch.setattr(mode.ui,name,Mock(return_value=None))
    monkeypatch.setattr(mode,"identify",lambda *a:(774,wheel,("BRASS",)))
    monkeypatch.setattr(mode.ui,"_same_play_surface",lambda *a:True)
    with patch("wordscaper.device.answer_list.time.sleep"):
        mode.play(native,SimpleNamespace(max_words=1,tesseract_cmd=None),Event(),keys,[{}])
        mode.ui.clear_popups(native,first,guard=lambda:None,retry_state=retry)
    assert native.tap.call_count==2
    assert native.tap.call_args.args[1]==(x,y)


def test_replay_deadline_from_last_release_each_pass():
    queue = mode.KeyLoop(("ELM","ORE","REM","LORE"))
    for start in (0,8,16):
        assert queue.ready(start)
        for i,word in enumerate(queue.answers):
            assert queue.pending[0]==word
            queue.submitted(start+i)
        assert not queue.ready(start+7.999)
        assert queue.ready(start+8)
        assert tuple(queue.pending)==queue.answers


def test_level_885_replays_without_preview():
    path = os.getenv("WORDSCAPER_885_ZIP")
    if not path:
        pytest.skip("Set WORDSCAPER_885_ZIP to the 064506 session")
    with zipfile.ZipFile(path) as z:
        events = [json.loads(line) for line in z.read("events.jsonl").splitlines()]
        actions = [x for x in events if x["event"]=="action_start" and x.get("word")]
        records = json.loads(z.read("session.json"))["frames"]
        with z.open(records[39]["path"]) as file:
            frame = Image.open(file).convert("RGB")
        frame.info.update(records[39])
    wheel = mode.ui.detect_wheel_letters(mode.ui.pil_to_bgr(frame),require_ring=True)
    queue = mode.KeyLoop(tuple(x["word"] for x in actions[:12]))
    assert queue.answers[:4]==("ELM","ORE","REM","LORE")
    d = device()
    d.capture_fresh = Mock(side_effect=AssertionError("no held reads"))
    with patch("wordscaper.device.native_ios.time.sleep"),patch(
            "wordscaper.vision.preview.SelectionPreview",side_effect=AssertionError):
        for start in (0,17,34):
            assert queue.ready(start)
            for i,word in enumerate(queue.answers):
                points = mode.ui.build_wheel_path(word,wheel)
                assert mode.submit(d,frame,points,wheel,word,False,lambda:None)=="submitted"
                assert d.send.call_args.args[1]=="up"
                queue.submitted(start+i)
    assert sum(c.args[1]=="up" for c in d.send.call_args_list)==36


def test_delayed_frame_gets_one_more_wheel_check_before_navigation(monkeypatch):
    before,wheel,_ = example()
    newer = before.copy()
    newer.info["native_frame_id"] = 2
    native,keys,stop = Mock(),Mock(),Event()
    keys.wait_to_start.side_effect = [True,False]
    native.capture.return_value = before
    last = newer.copy()
    last.info["native_frame_id"] = 3
    native.capture_fresh.side_effect = [newer,newer,last]
    native.swipe_points.return_value = "submitted"
    for name in ["detect_star_rush_timeout","prize_dash_panel","detect_circled_close",
                 "detect_level_button","completion_level"]:
        monkeypatch.setattr(mode.ui,name,Mock(return_value=None))
    monkeypatch.setattr(mode,"identify",lambda *a:(42,wheel,("BRASS","BASS")))
    monkeypatch.setattr(mode.ui,"_same_play_surface",Mock(side_effect=[True,True,False,True,True]))
    with patch("wordscaper.device.answer_list.time.sleep"),patch(
            "wordscaper.device.answer_list.time.monotonic",side_effect=range(100)):
        mode.play(native,SimpleNamespace(max_words=2,tesseract_cmd=None),stop,keys,[{}])
    assert native.swipe_points.call_count==2
    assert native.capture_fresh.call_count==3
    mode.ui.detect_level_button.assert_called_once()


def test_completion_during_replay_wait_stops_the_loop(monkeypatch):
    frame,wheel,_ = example()
    fresh = frame.copy()
    fresh.info["native_frame_id"] = 2
    native,keys,stop = Mock(),Mock(),Event()
    native.capture.return_value = frame
    native.capture_fresh.return_value = fresh
    native.swipe_points.return_value = "submitted"
    for name in ["detect_star_rush_timeout","prize_dash_panel","detect_circled_close",
                 "detect_level_button"]:
        monkeypatch.setattr(mode.ui,name,Mock(return_value=None))
    monkeypatch.setattr(mode.ui,"special_screen_hints",lambda frame:(False,False))
    monkeypatch.setattr(mode.ui,"completion_level",Mock(side_effect=[None,885]))
    monkeypatch.setattr(mode.ui,"skip_completion",Mock(side_effect=lambda *a,**k:stop.set()))
    monkeypatch.setattr(mode,"identify",lambda *a:(885,wheel,("BRASS",)))
    monkeypatch.setattr(mode.ui,"_same_play_surface",Mock(side_effect=[True,True,True,False]))
    with patch("wordscaper.device.answer_list.time.sleep"):
        mode.play(native,SimpleNamespace(max_words=0,tesseract_cmd=None),stop,keys,[{}])
    native.swipe_points.assert_called_once()
    mode.ui.skip_completion.assert_called_once()
    # The first call locates the initial board. The results frame should
    # skip home detection and generic popup OCR entirely.
    mode.ui.detect_level_button.assert_called_once()
    assert mode.ui.completion_level.call_count==2


def test_compact_results_animation_and_post_skip_screens():
    path = os.getenv("WORDSCAPER_2108_ZIP")
    if not path:
        pytest.skip("Supply the 050308 transition recording")
    with zipfile.ZipFile(path) as archive:
        frames = json.loads(archive.read("session.json"))["frames"]
        def read(i):
            with archive.open(frames[i]["path"]) as stream:
                return Image.open(stream).convert("RGB")
        for index,level in [(0,2108),(46,2109),(72,2110),(73,2110)]:
            assert mode.ui._verified_skip(read(index),None)==(level,(360,1196))
        # Reward animation with only the skip prompt, home, and live wheel.
        for index in (1,7,76,71):
            assert mode.ui._verified_skip(read(index),None) is None
        # Recheck the settled frame after the heading has moved upward.
        native = Mock()
        native.capture.side_effect = [read(73),read(7)]
        with patch.object(mode.ui,"detect_level_button",return_value=SimpleNamespace(level=2111)):
            mode.ui.skip_completion(native,2110,guard=lambda:None,perpetual=True)
        native.tap.assert_called_once()
        assert native.tap.call_args.args[1]==(360,1196)
