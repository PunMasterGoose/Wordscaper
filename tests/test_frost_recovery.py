"""Unknown color recovery with synthetic tiles and mocked OCR."""
import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PIL import Image, ImageDraw
from test_cyan_numbered_crossword import sample, TOP, BOTTOM
from wordscaper.device import red_play as play
from wordscaper.vision import red_crossword as vision


def colored_board(rgb):
    frame = sample(TOP | BOTTOM, color=rgb)
    ImageDraw.Draw(frame).rounded_rectangle((299,409,362,472),radius=5,fill="white")
    return frame


@pytest.mark.parametrize("color", [(65,77,222),(215,35,175),(50,190,80)])
def test_repeated_new_color_needs_physical_letter_tiles(color):
    frame = colored_board(color)
    layout = vision.unfamiliar_catalog_layout(frame)
    assert len(layout.tiles) == 7
    assert sum(vision.red_tile_faces(frame,layout).values()) == 6
    assert not vision.unfamiliar_catalog_layout(Image.new("RGB",frame.size,color))


def test_restart_requires_live_ring_catalog_and_completed_word():
    frame = colored_board((65,77,222))
    wheel = [SimpleNamespace(letter=ch,center=(360+150*math.cos(i*math.tau/4),
             1150+150*math.sin(i*math.tau/4))) for i,ch in enumerate("ACRT")]
    entries = [{"level":7,"wheel":"ACRT","answers":["CAT","ART","TAR"]}]
    def recover(glyphs):
        return play.recover_colored_catalog(frame,entries,lambda:glyphs,(1561,720,3))
    with patch.object(play,"observed_completed_words",return_value={"CAT"}) as read:
        assert recover(wheel)[1] == 7
        assert recover(wheel[:2]) is None
        read.return_value = set()
        assert recover(wheel) is None
        read.return_value = {"RAT"}
        assert recover(wheel) is None


def test_lost_preview_must_read_the_changed_slot():
    before = sample()
    after = sample(TOP,color=(65,77,222))
    layout = vision.red_layout(before,timed=True)
    changes = vision.unfamiliar_word_fills(before,after,layout,list(layout.tiles.values()),"CAT")
    assert len(changes) == 3
    with patch.object(play,"observed_completed_words",return_value={"CAT"}) as read:
        assert play._read_new_word(after,layout,[],changes,"CAT",None)
        assert len(read.call_args.args[1].slots) == 1
        assert not play._read_new_word(after,layout,[],changes,"ACT",None)
        changes.popitem()
        assert not play._read_new_word(after,layout,[],changes,"CAT",None)
