"""Replays use local recordings only. No device input."""
import json
import os
import zipfile
from unittest.mock import Mock

import pytest
from PIL import Image

from wordscaper.device.numbered_queue import NumberedQueue
from wordscaper.device.reliability import Session
from wordscaper.device.runner import _same_play_surface, pil_to_bgr, build_wheel_path
from wordscaper.vision.observation import FrameObservation
from wordscaper.vision.red_crossword import compact_countdown, numbered_header_matches
from wordscaper.vision.startup import game_screen_ready
from wordscaper.solver.answer_bank import load_answer_bank


def test_timer_queue_replay():
    path = os.getenv("WORDSCAPER_TIMER_ZIP")
    if not path:
        pytest.skip("Set WORDSCAPER_TIMER_ZIP to the Level 613 recording")
    with zipfile.ZipFile(path) as z:
        records = json.loads(z.read("session.json"))["frames"]
        def read(i):
            with z.open(records[i]["path"]) as file:
                return Image.open(file).convert("RGB")
        for i in range(len(records)):
            assert compact_countdown(read(i)), i
        first, second, expired = read(0), read(1), read(-1)
    assert not numbered_header_matches(first,second)
    assert game_screen_ready(expired) == "Timed crossword INOOPS"
    state = NumberedQueue()
    entries = load_answer_bank("data/wordscapes_answers.json")
    session = Session()
    native = Mock()
    native.capture_fresh.side_effect = [second,None]
    native.swipe_points.return_value = "match"
    assert state.step(native,FrameObservation(first,pil_to_bgr),entries,session,613,None,None,
                      guard=lambda:None,to_bgr=pil_to_bgr,same_surface=_same_play_surface,
                      build_path=build_wheel_path)
    assert state.countdown and len(state.record.answers)==13
    native.swipe_points.assert_called_once()
    assert state.matches(expired,pil_to_bgr(expired),_same_play_surface)
    expired.paste("black",(0,100,720,150))
    assert not state.matches(expired,pil_to_bgr(expired),_same_play_surface)
    second.paste("black",(0,920,720,1350))
    assert not state.matches(second,pil_to_bgr(second),_same_play_surface)


def test_badge_requires_colon_and_digits():
    from PIL import ImageDraw
    frame = Image.new("RGB",(720,1561),"black")
    draw = ImageDraw.Draw(frame)
    for x in (311,329,342):
        draw.rectangle((x,108,x+8,122),fill="white")
    assert not compact_countdown(frame)
    for y in (113,120):
        draw.rectangle((323,y,325,y+1),fill="white")
    assert compact_countdown(frame)
    draw.rectangle((340,106,355,124),fill="black")
    assert not compact_countdown(frame)


def test_restart_no_level_hint(tmp_path, monkeypatch):
    from threading import Event
    from types import SimpleNamespace
    from wordscaper.device import runner
    from wordscaper.device.supervisor import Supervisor
    path = os.getenv("WORDSCAPER_RESTART_ZIP")
    if not path:
        pytest.skip("Set WORDSCAPER_RESTART_ZIP to the cold restart recording")
    with zipfile.ZipFile(path) as z:
        records = json.loads(z.read("session.json"))["frames"]
        frames = []
        for i, record in enumerate(records[:8]):
            with z.open(record["path"]) as file:
                frame = Image.open(file).convert("RGB")
            frame.info["native_frame_id"] = i+1
            frames.append(frame)
    native, controls, stop = Mock(),Mock(),Event()
    controls.stopped.return_value = False
    controls.wait_to_start.side_effect = [True,False]
    native.capture.side_effect = [frames[0],frames[3]]
    native.capture_fresh.side_effect = [frames[1],frames[2],frames[4],frames[5]]
    def swipe(*args,**kwargs):
        if native.swipe_points.call_count==2:
            stop.set()
        return "match"
    native.swipe_points.side_effect = swipe
    dictionary = tmp_path/"dict.txt"
    dictionary.write_text("SPIN\nSNIP\n")
    args = SimpleNamespace(dictionary=dictionary,answer_bank="data/wordscapes_answers.json",
                           max_words=0,max_solutions=25,tesseract_cmd=None,
                           _control=Supervisor(Mock(slow=set(),dropped=0)))
    monkeypatch.setattr(runner,"DIAGNOSTICS",tmp_path)
    runner.run_interactive(native,args,stop,controls=controls)
    assert args._control.level==613
    assert [c.kwargs["target"] for c in native.swipe_points.call_args_list]==["SNIP","SPIN"]
    native.tap.assert_not_called()


def test_restart_rejects_ambiguous_board_or_new_overlay(monkeypatch):
    from types import SimpleNamespace as NS
    from wordscaper.device import numbered_queue as queue
    from PIL import ImageDraw
    frame = Image.new("RGB",(720,1561),"black")
    ImageDraw.Draw(frame).rectangle((0,210,360,790),fill="white")
    layout = NS(slots=[NS(length=3)]*3,tiles={})
    wheel = [NS(letter=c,center=(i*100,1000)) for i,c in enumerate("ART")]
    for name,value in dict(red_numbered_level=None,detect_level=None,
                           compact_countdown=True,glyph_lattice=layout,
                           detect_wheel_letters=wheel,complete_wheel=True,
                           observed_completed_words={"RAT","ART"}).items():
        monkeypatch.setattr(queue,name,Mock(return_value=value))
    entries = [dict(level=i,wheel="ART",answers=["ART","RAT","TAR"]) for i in (1,2)]
    native = Mock()
    native.capture_fresh.return_value = Image.new("RGB",frame.size,"gray")
    def run(rows):
        return NumberedQueue().step(native,FrameObservation(frame,pil_to_bgr),rows,Session(),
            None,None,None,guard=lambda:None,to_bgr=pil_to_bgr,
            same_surface=lambda *args:True,build_path=lambda *args:[])
    assert run(entries) is False
    native.capture_fresh.assert_not_called()
    assert run(entries[:1]) is None
    native.capture_fresh.assert_called_once()
    native.swipe_points.assert_not_called()
