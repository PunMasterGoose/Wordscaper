import json
import os
import zipfile
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from wordscaper.device import answer_list as mode
from wordscaper.solver.lexicon import Lexicon


def frames(path, indices):
    if not path:
        pytest.skip("Supply the local Word Drop recording")
    with zipfile.ZipFile(path) as z:
        records = json.loads(z.read("session.json"))["frames"]
        for i in indices:
            with z.open(records[i]["path"]) as file:
                frame = Image.open(file).convert("RGB")
            frame.info.update(records[i])
            yield frame


def test_list_bonus_precedes_home_ocr(monkeypatch):
    first,second = frames(os.getenv("WORDSCAPER_BONUS_ZIP"),[0,1])
    native,keys,stop = Mock(),Mock(),Event()
    native.capture.return_value = first
    native.capture_fresh.return_value = second
    keys.wait_to_start.return_value = True
    native.tap.side_effect = lambda *a:stop.set()
    monkeypatch.setattr(mode.ui,"detect_level_button",Mock(side_effect=AssertionError))
    args = SimpleNamespace(max_words=0,tesseract_cmd=None)
    mode.play(native,args,stop,keys,[{}])
    native.tap.assert_called_once_with(second,(360,1095))
    native.swipe_points.assert_not_called()


def test_real_bonus_wheel_and_counter_preflight():
    root = os.getenv("WORDSCAPER_REPLAYS")
    path = Path(root)/"ios_20261229_210642_376259.zip" if root else None
    first,next_board,still = frames(path,[0,2,4])
    native = Mock()
    fresh = first.copy()
    fresh.info["native_frame_id"]+=1
    native.capture_fresh.side_effect = [next_board,fresh]
    native.swipe_points.return_value = "match"
    drop = mode.BonusList()
    lexicon = Lexicon(["STONE","EON"])
    for i in range(2):
        drop.step(native,first,mode.ui.pil_to_bgr(first),4,lexicon,[],None,lambda:None)
        assert native.swipe_points.call_count==i
    assert native.swipe_points.call_args.kwargs["target"]=="STONE"
    assert native.swipe_points.call_args.kwargs["require_preview"]
    assert native.swipe_points.call_args.kwargs["word_drop"]
    assert mode.ui.word_drop_count(still,None)==2
    assert list(drop.queue.pending)==["EON"]


def test_held_bubbles_release_without_retracing(monkeypatch):
    from wordscaper.device.native_ios import NativeIOS
    from wordscaper.vision.preview import WordDropPreview
    path = os.getenv("WORDSCAPER_BUBBLES_ZIP")
    words = ["STRAND","SEDAN","STEAD","SATED","STERN","TREND"]
    samples = list(frames(path,range(4,22)))
    wheel = mode.ui.detect_wheel_letters(mode.ui.pil_to_bgr(samples[0]),require_ring=True)
    native = NativeIOS(None,None,None,("down","move","up"))
    monkeypatch.setattr(mode.time,"sleep",lambda _:None)
    for i,word in enumerate(words):
        before,held,after = samples[3*i:3*i+3]
        native.send = Mock()
        native.capture_fresh = Mock(side_effect=[held])
        path_points = mode.ui.build_wheel_path(word,wheel)
        assert mode.submit(native,before,path_points,wheel,word,True,lambda:None,word_drop=True)=="match"
        native.capture_fresh.assert_called_once()
        assert native.send.call_args.args[1]=="up"
        assert native.last_preview_text==word
        assert WordDropPreview(held,wheel,word).read(held) is None
        assert WordDropPreview(before,wheel,word).read(after) is None
        other = WordDropPreview(before,wheel,word[::-1])
        other.observe(held)
        assert other.verdict()!="match"
        partial = held.copy()
        partial.paste(before.crop((330,780,400,870)),(330,780))
        assert WordDropPreview(before,wheel,word).read(partial)!=word
