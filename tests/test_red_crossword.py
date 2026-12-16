"""Timed crimson boards are not catalog/green crosswords."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock,patch
import numpy as np
from PIL import Image,ImageDraw

from wordscaper.vision import red_crossword as red
from wordscaper.solver.lexicon import Lexicon


def sample():
    # The observed structure contains a disconnected completed BRED row
    # and a six-letter partially hinted word. No screenshot asset needed.
    im=Image.new("RGB",(720,1561),(175,76,54))
    d=ImageDraw.Draw(im)
    rows=("BRED....",".....BID","biR__E..","..I..D..","..D.....","..E.....")
    for r,row in enumerate(rows):
        for c,ch in enumerate(row):
            if ch==".":
                continue
            x,y=22+86*c,278+86*r
            filled=ch.isupper()
            d.rounded_rectangle((x,y,x+79,y+79),radius=7,
                fill=(201,2,61) if filled else (212,180,173))
    return im


def test_crimson_grid_allows_disconnected_words_and_pale_hints():
    im=sample()
    layout=red.red_layout(im)
    assert layout is not None
    assert len(layout.tiles)==17
    assert sum(t.filled for t in layout.tiles.values())==13
    assert sorted(s.length for s in layout.slots)==[3,3,4,4,6]
    expected={62:"B",148:"I",234:"R",490:"E"}
    def read(frame,tile,cmd):
        x,y=tile.center
        return next((v for k,v in expected.items() if abs(x-k)<=4),None)
    wheel=[SimpleNamespace(letter=ch) for ch in "BDEIIR"]
    with patch.object(red,"read_letter",side_effect=read), \
         patch.object(red,"resolve_tesseract_cmd",return_value="tesseract"):
        opts=red.red_candidates(im,layout,wheel,Lexicon(["BIRDIE","BRIDE","BRED"]),[])
    assert [c.word for c in opts]==["BIRDIE"]
    assert opts[0].pattern=="BIR__E"
    assert len(opts[0].blanks)==4


def test_red_background_does_not_make_a_timed_grid():
    im=Image.new("RGB",(720,1561),(198,18,22))
    assert red.red_layout(im) is None


def test_red_filled_uses_crimson_not_green_or_pale():
    im=sample()
    layout=red.red_layout(im)
    assert all(red.red_filled(im,t)==t.filled for t in layout.tiles.values())
    pale=next(t for t in layout.tiles.values() if not t.filled)
    d=ImageDraw.Draw(im)
    d.rectangle((pale.x,pale.y,pale.x+pale.width,pale.y+pale.height),fill=(201,2,61))
    assert red.red_filled(im,pale)


def test_timed_blank_board_requires_timer_and_real_squares():
    im=sample()
    a=np.array(im)
    a[red._red(a)]=(212,180,173)
    im=Image.fromarray(a)
    with patch.object(red,"_timer",return_value=False):
        assert red.red_layout(im) is None
    with patch.object(red,"_timer",return_value=True):
        layout=red.red_layout(im)
    assert layout is not None and not any(t.filled for t in layout.tiles.values())


def test_red_play_confirms_only_red_changes_and_not_green_or_old_tiles():
    from wordscaper.device import red_play
    from wordscaper.vision.wheel import WheelLetter
    import math
    im=sample()
    layout=red.red_layout(im)
    blanks=tuple(t for t in layout.tiles.values() if not t.filled)
    candidate=red.RedCandidate("BIRDIE",blanks,"BIR__E")
    completed=im.copy()
    d=ImageDraw.Draw(completed)
    for t in blanks:
        d.rectangle((t.x,t.y,t.x+t.width-1,t.y+t.height-1),fill=(201,2,61))
    wheel=[WheelLetter(c,round(360+150*math.cos(i*math.tau/6))-20,
                      round(1150+150*math.sin(i*math.tau/6))-40,40,80)
           for i,c in enumerate("BDEIIR")]
    native=Mock()
    native.capture.return_value=im.copy()
    native.capture_fresh.side_effect=[completed,completed.copy()]
    with patch.object(red_play,"detect_wheel_letters",return_value=wheel), \
         patch.object(red_play,"red_candidates",return_value=[candidate]):
        progressed,latest=red_play.play_red_crossword(
            native,im,layout,red_play.RedPlayState(),guard=lambda:None,
            tesseract_cmd="tesseract",to_bgr=lambda x:np.asarray(x),
            same_surface=lambda *a:True,build_path=lambda w,wh:w,
            lexicon=Lexicon(["BIRDIE"]),entries=[])
    assert progressed
    native.swipe_points.assert_called_once()
    assert native.swipe_points.call_args.args[1]=="BIRDIE"
