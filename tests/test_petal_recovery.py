"""Regression checks for opaque black blanks on bright scenery."""
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from wordscaper.vision import red_crossword as vision


def board(filled):
    frame = Image.new("RGB", (720, 1561), (225, 217, 238))
    draw = ImageDraw.Draw(frame)
    for row, line in enumerate(("..DEER", "..._._", "REEKED", "E.....", "E.REED", "K.....")):
        for col, letter in enumerate(line):
            if letter == ".":
                continue
            x, y = 67 + col*99, 207 + row*99
            color = (214, 0, 121) if filled and letter != "_" else "black"
            draw.rounded_rectangle((x,y,x+92,y+92), radius=8, fill=color)
            if not filled and row == 4 and col >= 2:
                draw.ellipse((x+15,y+15,x+77,y+77),fill=(250,177,0))
    return frame


def test_solid_black_reward_board_and_last_two_blanks():
    with patch.object(vision, "red_numbered_level", return_value=481):
        initial = vision.red_layout(board(False), timed=False)
    assert len(initial.tiles) == 19
    assert not any(t.filled for t in initial.tiles.values())
    frame = board(True)
    final = vision.red_layout(frame, timed=False)
    assert sorted(s.length for s in final.slots) == [3,3,4,4,4,6]
    tracked, faces = vision.refresh_red_layout(frame, initial)
    assert len(faces) == 19 and sum(faces.values()) == 17
    assert len(tracked.tiles) == len(final.tiles) == 19
    assert sum(not t.filled for t in final.tiles.values()) == 2


def test_dark_stripe_is_not_a_solid_blank():
    pixels = np.full((300,300,3), 230, dtype=np.uint8)
    pixels[105:196] = 0
    assert not vision._dark_face(pixels,150,150,92)


def test_pastel_header_keeps_only_white_text():
    frame = board(False)
    ImageDraw.Draw(frame).rectangle((285,125,430,145), fill="white")
    assert vision.numbered_header_mask(frame).sum() == 146*21
