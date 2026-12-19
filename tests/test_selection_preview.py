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
