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
