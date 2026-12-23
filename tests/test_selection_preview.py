from collections import Counter
from itertools import product
from unittest.mock import Mock,patch
from PIL import Image, ImageDraw, ImageFont
from wordscaper.vision.preview import SelectionPreview
from wordscaper.vision.wheel import WheelLetter
from wordscaper.device.native_ios import NativeIOS
from wordscaper.solver.lexicon import Lexicon


def example():
    before=Image.new("RGB",(720,1561),"#425478")
    draw=ImageDraw.Draw(before)
    font=ImageFont.load_default(size=72)
    wheel=[]
    for i,ch in enumerate("BRASS"):
        x,y=100+i*115,1140
        left,top,right,bottom=draw.textbbox((x,y),ch,font=font)
        draw.text((x,y),ch,font=font,fill="white")
        wheel.append(WheelLetter(ch,left,top,right-left,bottom-top))
    before.info["native_frame_id"]=1

    def frame(word,n):
        image=before.copy()
        image.info["native_frame_id"]=n
        draw=ImageDraw.Draw(image)
        draw.rounded_rectangle((160,840,560,940),25,fill="#b00238")
        x=360-(sum(g.width for g in wheel[:len(word)])+9*(len(word)-1))//2
        for ch in word:
            g=next(g for g in wheel if g.letter==ch)
            image.paste(before.crop((g.x,g.y,g.x+g.width,g.y+g.height)),(x,865))
            x+=g.width+9
        return image
    return before,wheel,frame


def test_preview_requires_stable_non_prefix_conflict():
    before,wheel,frame=example()
    p=SelectionPreview(before,wheel,"BRASS")
    assert p.read(before) is None
    for word in ["BRAS","BRAS","BASS"]:
        p.observe(frame(word,2))
        assert p.verdict()=="unknown"
    p.observe(frame("BASS",3))
    assert p.verdict()=="mismatch"
    p.observe(frame("BRASS",4))
    assert p.verdict()=="match"


def test_preview_uses_fresh_frames_before_release(monkeypatch):
    monkeypatch.delenv("WORDSCAPER_PREVIEW",raising=False)
    before,wheel,frame=example()
    device=NativeIOS(None,None,None,("down","move","up"))
    device.send=Mock()
    def fresh(last,timeout):
        assert device.send.call_args.args[-1]=="move" and timeout==0
        return frame("BASS",last.info["native_frame_id"]+1)
    device.capture_fresh=fresh
    with patch("wordscaper.device.native_ios.time.sleep"):
        assert device.swipe_points(before,[g.center for g in wheel],target="BRASS",wheel=wheel)=="mismatch"
        assert device.send.call_args.args[-1]=="up"
        device.capture_fresh=lambda *a,**kw:None
        assert device.swipe_points(before,[g.center for g in wheel],target="BRASS",wheel=wheel)=="unknown"


def test_subset_index_keeps_duplicates_and_order():
    words=["".join(x) for x in product("ABCDEF",repeat=4)]
    lex=Lexicon(words)
    for wheel in ["ABBA","AAABBC","ABCDEFG","AB","AABBCCDDEE"]:
        assert lex.candidates(wheel,4)==sorted(w for w in words if not Counter(w)-Counter(wheel))


def test_delayed_last_letter_only_upgrades_complete_selection(monkeypatch):
    monkeypatch.delenv("WORDSCAPER_PREVIEW",raising=False)
    before,wheel,frame=example()
    for final,expected in [("BRASS","match"),("BRAS","unknown"),("BASS","unknown")]:
        device=NativeIOS(None,None,None,("down","move","up"))
        device.send=Mock()
        def fresh(last,timeout):
            n=last.info["native_frame_id"]+1
            if n>=4:
                assert device.send.call_args.args[-1]=="up"
            return frame(final if n==5 else "BRAS",n)
        device.capture_fresh=fresh
        with patch("wordscaper.device.native_ios.time.sleep"):
            assert device.swipe_points(before,[g.center for g in wheel],
                                       target="BRASS",wheel=wheel,fast=True)==expected


def test_first_red_word_interrupts_green_wait_without_credit():
    from wordscaper.device.runner import wait_for_any_slot_confirmation,pil_to_bgr
    from wordscaper.models import Cell,Tile,GridLayout,build_slots
    before=Image.new("RGB",(720,1561),(20,60,100))
    tiles={}
    for col in range(6):
        cell=Cell(0,col)
        x=40+108*col
        tiles[cell]=Tile(cell,x,430,100,100)
        before.paste((175,190,210),(x,430,x+100,530))
    layout=GridLayout(1,6,tiles,build_slots(tiles))
    after=before.copy()
    for tile in tiles.values():
        after.paste((195,0,22),(tile.x,430,tile.x+100,530))
    native=Mock()
    native.capture_fresh.side_effect=[after,before,after,after.copy()]
    _,check=wait_for_any_slot_confirmation(native,before,pil_to_bgr(before),layout,
                                           layout.slots,poll_interval=0)
    assert native.capture_fresh.call_count==4
    assert check["mode"]=="red-handoff" and not check["accepted"]
    assert not check["matched_slot_ids"]


def test_verification_reuses_delayed_preview_without_more_captures(monkeypatch):
    from wordscaper.device.native_ios import PreviewCheck
    monkeypatch.delenv("WORDSCAPER_PREVIEW", raising=False)
    before, wheel, frame = example()
    reader = Mock()
    reader.capture.side_effect = [frame("BRAS", n) for n in range(2, 6)]
    device = NativeIOS(reader, None, None, ("down", "move", "up"))
    device.send = Mock()
    with patch("wordscaper.device.native_ios.time.sleep") as sleep, \
         patch("wordscaper.device.native_ios.time.monotonic", return_value=1.) as clock:
        verdict = device.swipe_points(before, [g.center for g in wheel],
                                      target="BRASS", wheel=wheel, fast=True)
        assert verdict == "unknown"
        sleep.reset_mock()
        check = PreviewCheck(device, "BRASS", verdict)
        clock.return_value = 1.14
        check.observe(frame("BRASS", 5))  # same frame id as last post-lift read
        check.observe(frame("BRAS", 6))
        check.observe(frame("BASS", 7))
        assert check.verdict == "unknown"
        check.observe(frame("BRASS", 8))
        assert check.verdict == "match"
        assert PreviewCheck(device, "BRASS", verdict).remaining == 0
        assert reader.capture.call_count == 4
        sleep.assert_not_called()


def test_late_selection_is_bounded_and_scoped():
    from wordscaper.device.native_ios import PreviewCheck
    before, wheel, frame = example()
    device = NativeIOS(None, None, None, ("down", "move", "up"))
    preview = SelectionPreview(before, wheel, "BRASS")
    full = frame("BRASS", 10)
    with patch("wordscaper.device.native_ios.time.monotonic", return_value=1.):
        for target, verdict, released in [("BRASS", "unknown", .60),
                                           ("BASS", "unknown", .90),
                                           ("BRASS", "mismatch", .90)]:
            device._pending_preview = (preview, released, 1)
            check = PreviewCheck(device, target, verdict)
            check.observe(full)
            assert check.verdict == verdict
        device._pending_preview = (preview, .90, 1)
        check = PreviewCheck(device, "BRASS", "unknown")
        for n in range(2, 8):
            check.observe(frame("BRAS", n))
        check.observe(full)
        assert check.verdict == "unknown"


def test_star_rush_blue_glyphs_need_yellow_preview_background():
    before,wheel,frame=example()
    im=frame("BRASS",2)
    # Transform only the selection crop's original red bubble and white text
    # into the observed Star Rush lemon and navy colors; leave wheel templates.
    import numpy as np
    crop=np.asarray(im.crop((150,830,570,950))).copy()
    orig=crop.copy()
    red=(orig[:,:,0]>100)&(orig[:,:,1]<25)&(orig[:,:,2]<90)
    white=orig.min(axis=2)>180
    crop[red]=(252,255,59)
    crop[white]=(5,27,142)
    im.paste(Image.fromarray(crop),(150,830))
    reader=SelectionPreview(before,wheel,"BRASS")
    assert reader.read(im)=="BRASS"
    crop[red]=(160,120,170)
    im.paste(Image.fromarray(crop),(150,830))
    assert reader.read(im) is None
