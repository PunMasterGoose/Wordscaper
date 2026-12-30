import json
import os
import zipfile
from unittest.mock import Mock, patch

import pytest
from PIL import Image, ImageDraw, ImageFont

from phonebotcore.lab.session import RecordedTransport
from wordscaper.device.native_ios import NativeIOS
from wordscaper.device.runner import pil_to_bgr, detect_wheel_letters
from wordscaper.vision.preview import SelectionPreview
from wordscaper.vision.wheel import WheelLetter


def spaced(word):
    base = Image.new("RGB",(720,1561),"#324469")
    draw = ImageDraw.Draw(base)
    font = ImageFont.load_default(size=80)
    glyphs = {}
    for i,ch in enumerate("PALMO"):
        at = (100+110*i,1100)
        x,y,r,b = draw.textbbox(at,ch,font=font)
        draw.text(at,ch,font=font,fill="white")
        glyphs[ch] = WheelLetter(ch,x,y,r-x,b-y)
    held = base.copy()
    pieces = []
    for ch in word:
        g = glyphs[ch]
        ink = base.crop((g.x,g.y,g.x+g.width,g.y+g.height)).getchannel("R").point(lambda x:255 if x>160 else 0)
        pieces.append(ink.crop(ink.getbbox()))
    gaps = [-8 if word[i:i+2]=="PA" else 6 for i in range(len(word)-1)]+[0]
    x = (720-sum(p.width for p in pieces)-sum(gaps))//2
    for piece,gap in zip(pieces,gaps):
        held.paste("white",(x,841,x+piece.width,841+piece.height),piece)
        x += piece.width+gap
    return base,list(glyphs.values()),held


@pytest.mark.parametrize("word",["PAL","OPAL","PALM"])
def test_overlapping_boxes_are_independent_letters(word):
    base,wheel,held = spaced(word)
    preview = SelectionPreview(base,wheel,word)
    assert preview.read(held)==word
    assert preview.read(base) is None
    assert SelectionPreview(held,wheel,word).read(held) is None
    wrong = SelectionPreview(base,wheel,"MAP")
    wrong.observe(held)
    assert wrong.verdict()!="match"


def test_record_only_failed_held_frame_after_lift():
    base,wheel,held = spaced("PAL")
    base.info["native_frame_id"]=1
    held.info["native_frame_id"]=2
    device = NativeIOS(None,None,None,("down","move","up"))
    device.send = Mock()
    device.capture_fresh = Mock(return_value=held)
    recorder = Mock()
    recorder.clock.return_value = 0
    native = RecordedTransport(device,recorder)
    with patch("wordscaper.device.native_ios.time.sleep"),patch(
            "wordscaper.device.native_ios.time.monotonic",side_effect=range(20)):
        assert native.swipe_points(base,[g.center for g in wheel[:3]],target="MAP",
                                   wheel=wheel,require_preview=True)!="match"
    assert device.send.call_args.args[1]=="up"
    assert recorder.frame.call_args.args[0] is held
    assert recorder.frame.call_args.kwargs["reason"]=="unverified_held_preview"


def test_faded_selections_and_lingering_preview():
    path = os.getenv("WORDSCAPER_PAL_ZIP")
    if not path:
        pytest.skip("Set WORDSCAPER_PAL_ZIP to the Level 620 recording")
    with zipfile.ZipFile(path) as z:
        records = json.loads(z.read("session.json"))["frames"]
        def read(i):
            with z.open(records[i]["path"]) as file:
                return Image.open(file).convert("RGB")
        wheel = detect_wheel_letters(pil_to_bgr(read(49)),require_ring=True)
        for i,word in [(40,"LAM"),(46,"MOB"),(52,"BALM"),(56,"LAMP"),(58,"LOAM"),(64,"APLOMB")]:
            assert SelectionPreview(read(i-1),wheel,word).read(read(i))==word
        prior = SelectionPreview(read(29),wheel,"AMP")
        assert prior.read(read(31))=="AMP"
        assert prior.read(read(33)) is None


def test_order_uses_strokes_even_with_deep_overlap():
    import numpy as np
    from wordscaper.vision.preview import _ordered_strokes

    pixels = np.zeros((20,23),dtype=int)
    pixels[:,0:3] = 1
    pixels[17:,:15] = 1
    pixels[:,19:] = 2
    pixels[:3,6:] = 2
    row = [(0,0,15,20,1),(6,0,17,20,2)]
    assert _ordered_strokes(pixels,row)
    # Same bounding rectangles, but now a stroke wraps around the other.
    pixels[:,6:8] = 2
    assert not _ordered_strokes(pixels,row)


def test_replay_held_kerning_and_partial():
    path = os.getenv("WORDSCAPER_KERNING_ZIP")
    if not path:
        pytest.skip("Set WORDSCAPER_KERNING_ZIP to the Level 627 recording")
    with zipfile.ZipFile(path) as z:
        frames = json.loads(z.read("session.json"))["frames"]

        def read(i):
            with z.open(frames[i]["path"]) as file:
                image = Image.open(file).convert("RGB")
            image.info.update(frames[i])
            return image

        wheel = detect_wheel_letters(pil_to_bgr(read(22)),require_ring=True)
        device = NativeIOS(None,None,None,("down","move","up"))
        points = [next(g.center for g in wheel if g.letter==ch) for ch in "HARDLY"]
        rejected = [i for i,f in enumerate(frames) if f["reason"]=="unverified_held_preview"]
        assert len(rejected)==12
        # The first held frame shows only L. It must not confirm LAD.
        assert SelectionPreview(read(3),wheel,"LAD").read(read(4)) is None
        for i in rejected[1:]:
            before,held = read(i-1),read(i)
            device.send = Mock()
            device.capture_fresh = Mock(side_effect=[held])
            with patch("wordscaper.device.native_ios.time.sleep"):
                result = device.swipe_points(before,points,target="HARDLY",wheel=wheel,
                                             require_preview=True)
            assert result=="match"
            device.capture_fresh.assert_called_once()
            assert device.send.call_args.args[1]=="up"
            wrong = SelectionPreview(before,wheel,"HARDY")
            wrong.observe(held)
            assert wrong.verdict()!="match"
            assert SelectionPreview(held,wheel,"HARDLY").read(held) is None
