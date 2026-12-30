"""Home identity must survive a missing label without granting a tap."""
import os
import zipfile
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw

from test_lab_replay_v2 import frames
from wordscaper.device import runner
from wordscaper.device.failure_reports import identify_game
from wordscaper.vision import startup, level_button as lb
from phonebotcore.startup import wait_for_game


def synthetic():
    image = Image.new("RGB",(360,780),(25,40,70))
    draw = ImageDraw.Draw(image)
    draw.ellipse((68,128,102,162),fill=(240,184,22))
    for x in (108,138,168,198,228,258,288,318):
        draw.rectangle((x,130,x+16,159),fill="white")
    for x in (43,112,180,317):
        draw.ellipse((x-23,631,x+23,677),outline="white",width=4)
    return image


def test_logo_only_needs_footer_and_sun():
    home=synthetic()
    assert lb.home_landmarks(runner.pil_to_bgr(home))
    for box in [(0,590,360,780),(0,100,360,200),(55,120,104,170),(105,120,360,170)]:
        frame=home.copy()
        frame.paste("black",box)
        assert not lb.home_landmarks(runner.pil_to_bgr(frame))


def test_launch_recognizes_home_without_authorizing_unknown_button(monkeypatch):
    frame=synthetic()
    monkeypatch.setattr(startup,"detect_level_button",Mock(side_effect=AssertionError))
    assert wait_for_game(frame,Mock(),startup.game_screen_ready)=="Wordscapes home screen"
    native=Mock()
    assert runner.open_level_if_visible(native,frame,guard=lambda:None)==(frame,None)
    native.tap.assert_not_called()


@pytest.mark.parametrize("name,level",[("072903_754530",511),("075932_900699",531)])
def test_home_without_readable_rim_or_logo(name,level,monkeypatch):
    frame=next(frames(name,[-1]))
    monkeypatch.setattr(lb,"_colored_button_outlines",lambda *a,**k:[])
    monkeypatch.setattr(lb,"button_outlines",lambda *a,**k:[])
    monkeypatch.setattr(lb,"_home_logo",lambda *a:False)
    assert lb.detect_level_button(runner.pil_to_bgr(frame)).level==level
    frame.paste("black",(100,870,620,1240))
    for size in [frame.size,(540,1170)]:
        reduced=frame.resize(size)
        assert identify_game(reduced,None)=="Wordscapes home screen"
        probe=lb.probe_level_screen(runner.pil_to_bgr(reduced))
        assert probe.waiting_for_label and probe.button is None


def test_seasonal_home_and_modal():
    path=os.getenv("WORDSCAPER_410_ZIP")
    if not path:
        pytest.skip("Set WORDSCAPER_410_ZIP to the level 410 Lab recording")
    with zipfile.ZipFile(path) as z:
        for i in range(1,11):
            with z.open(f"frames/frame_{i:07d}.png") as source:
                frame=Image.open(source).convert("RGB")
                assert lb.home_landmarks(runner.pil_to_bgr(frame)) == (i not in (2,3,4))


def test_crossword_not_home():
    frame=next(frames("084227_245802",[-1]))
    assert not lb.home_landmarks(runner.pil_to_bgr(frame))


def test_event_home_replay():
    import json
    path = os.getenv("WORDSCAPER_HOME_ZIP")
    if not path:
        pytest.skip("Set WORDSCAPER_HOME_ZIP to the level 612 autumn recording")
    with zipfile.ZipFile(path) as z:
        records = json.loads(z.read("session.json"))["frames"]
        assert len(records) == 28
        for record in records:
            with z.open(record["path"]) as source:
                frame = Image.open(source).convert("RGB")
            assert startup.game_screen_ready(frame) == "Wordscapes home screen"
            button = lb.detect_level_button(runner.pil_to_bgr(frame))
            assert button and button.level == 612
            assert 350 <= button.center[0] <= 370 and 1080 <= button.center[1] <= 1100
        frame.paste("black",(236,1064,483,1120))
        assert startup.game_screen_ready(frame) == "Wordscapes home screen"
        assert lb.detect_level_button(runner.pil_to_bgr(frame)) is None
        frame.paste("black",(0,1250,720,1450))
        assert not lb.home_landmarks(runner.pil_to_bgr(frame))
