"""Staged recovery on a partially filled high-contrast board."""
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from PIL import Image

from test_frost_recovery import colored_board
from wordscaper.device import red_play as play
from wordscaper.vision import red_crossword as vision


def test_missing_color_seed_is_measured_again():
    frame = colored_board((65, 77, 222))
    boxes = vision._square_boxes
    with patch.object(vision, "_square_boxes", side_effect=lambda *args: boxes(*args)[1:]):
        layout = vision.unfamiliar_catalog_layout(frame)
    assert len(layout.tiles) == 7
    assert sum(t.filled for t in layout.tiles.values()) == 6


def test_retention_rechecks_faces_and_surface():
    frame = colored_board((65, 77, 222))
    layout = vision.unfamiliar_catalog_layout(frame)
    cell = next(c for c,t in layout.tiles.items() if t.filled)
    layout.tiles[cell] = replace(layout.tiles[cell], filled=False, fill_rgb=None)
    scan = vision.RedScan("ACRT", ("A_T",), [], [], level=7,
                          bank_status="matched", bank_answers=("CAT", "ART", "TAR"))
    image = np.asarray(frame)
    state = play.RedPlayState(layout=layout, scan=scan, reference=image, level=7,
                              confirmed={"CAT"}, attempts={"TAR": 1})
    assert not state.retain_verified(frame, image, lambda *args: False)
    blank = Image.new("RGB", frame.size, "black")
    assert not state.retain_verified(blank, np.asarray(blank), lambda *args: True)
    assert state.retain_verified(frame, image, lambda *args: True)
    assert state.layout.tiles.keys() == layout.tiles.keys()
    assert state.layout.tiles[cell].fill_rgb is not None
    assert sum(t.filled for t in state.layout.tiles.values()) == 6
    assert state.confirmed == {"CAT"} and state.attempts == {"TAR": 1}
    state.level = 8
    assert not state.retain_verified(frame, image, lambda *args: True)


def test_short_wait_requires_current_video():
    info = dict(native_frame_id=5, native_frame_interval=.04,
                native_published_at=9.95, native_conversion_age=.03)
    assert play._healthy_frame(info, 10, 4)
    assert not play._healthy_frame(info, 10, 5)
    assert not play._healthy_frame(info, 11, 4)
    assert not play._healthy_frame(dict(info, native_frame_interval=.2), 10, 4)
    assert not play._healthy_frame({}, 10, 4)


def test_closed_five_letter_slot_cannot_reopen_on_missing_glyph():
    from types import SimpleNamespace as Obj
    from wordscaper.device.reliability import Session

    frame = Image.new("RGB", (720, 1561))
    slots = [Obj(length=len(row), cells=tuple(range(start, start+len(row))))
             for start,row in [(0, "_AG"), (3, "_EG"), (6, "GRA_E")]]
    tiles = {i: Obj(cell=i, filled=i not in (0, 3)) for i in range(11)}
    layout = Obj(slots=slots, tiles=tiles)
    wheel = [Obj(letter=c) for c in "AEGLRV"]
    entries = [dict(level=472, wheel="AEGLRV", answers=["LAG", "LEG", "GRAVE"])]
    with patch.object(vision, "_wheel_templates", return_value={}), patch.object(
            vision, "_cached_tile_letter", side_effect=list("_AG_EGGRA_E")):
        scan = vision.scan_red_candidates(frame, layout, wheel, None, entries, level=472)
    state = play.RedPlayState(session=Session(), scan=scan, layout=layout)
    assert [c.word for c in play._pending(state)] == ["LAG", "LEG"]
    state.confirmed.add("LAG")
    assert [c.word for c in play._pending(state)] == ["LEG"]
    state.confirmed.add("LEG")
    assert not play._pending(state)
