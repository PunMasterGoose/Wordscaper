from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock, patch
import math

import numpy as np
import pytest

from wordscaper.device import bank_first, red_play
from wordscaper.vision.red_crossword import RedCandidate, RedScan
from wordscaper.solver.answer_bank import load_answer_bank, entries_for_level


def test_only_unique_fresh_crossings_can_reopen_a_word():
    candidate = RedCandidate("AIR", ((1, 2),), "A_R")
    scan = RedScan("AILLPR", ("A_R",), [candidate], [], 432, "matched", ("AIR", "RAP"))
    state = red_play.RedPlayState(level=432, scan=scan, confirmed={"AIR"},
        wheel=[SimpleNamespace(letter=c) for c in scan.letters])
    assert not red_play._pending(state)
    assert red_play._endgame_retry(state) == [candidate]
    for attr, value in (("bank_answers", ("AIR", "ALR")), ("completed", ("AIR",)),
                        ("bank_status", "wheel-mismatch"), ("level", 439)):
        with patch.object(scan, attr, value):
            assert not red_play._endgame_retry(state)
    for attr, value in (("reopened", {"AIR"}), ("attempts", {"AIR": 3}), ("wheel", [])):
        with patch.object(state, attr, value):
            assert not red_play._endgame_retry(state)


@pytest.mark.parametrize("heading", [439, 432, None])
def test_wrong_home_digit_requires_matching_live_heading_and_ring(heading):
    image = np.zeros((1561, 720, 3), np.uint8)
    native = Mock()
    native.capture.return_value = image
    state = bank_first.BankFirstState()
    glyphs = [SimpleNamespace(letter=c, center=(360+150*math.cos(i*math.pi/3),
              1150+150*math.sin(i*math.pi/3))) for i,c in enumerate("CDEKOO")]
    bank = load_answer_bank("data/wordscapes_answers.json")
    def run():
        return bank_first.play_bank_first(native, image, bank, state, opened_level=432,
            observed_wheel=glyphs, previously_confirmed={"COOKED"}, tesseract_cmd=None,
            guard=Mock(side_effect=RuntimeError("before swipe")), to_bgr=lambda a:a,
            same_surface=lambda *a:True, build_path=None, completion_level=None)
    with patch.object(bank_first, "detect_level", return_value=heading), \
         patch.object(bank_first, "detect_grid", side_effect=ValueError()), \
         patch.object(bank_first, "same_header", return_value=True):
        if heading == 439:
            with pytest.raises(RuntimeError, match="before swipe"):
                run()
            assert state.level == 439 and not state.confirmed
        else:
            assert run()[0] is False
            assert state.entry is None
    native.swipe_points.assert_not_called()


def test_recorded_catalog_and_last_crossing():
    entries = load_answer_bank("data/wordscapes_answers.json")
    for level in range(410, 447):
        row, = entries_for_level(entries, level)
        words = row["answers"]
        assert len(set(words)) == len(words)
        assert all(not (Counter(w)-Counter(row["wheel"])) for w in words)
        assert any(Counter(w) == Counter(row["wheel"]) for w in words)
    for level, word in [(430,"LEAF"), (432,"PAIR"), (439,"COKE"), (441,"DRY")]:
        assert word in entries_for_level(entries, level)[0]["answers"]
    answers = entries_for_level(entries, 443)[0]["answers"]
    assert [w for w in answers if len(w)==3 and w[1:]=="ES"] == ["YES"]
    assert [w for w in answers if len(w)==3 and w[::2]=="YA"] == ["YEA"]


def test_detached_reward_row_is_visible_at_scan_and_preflight():
    from PIL import Image, ImageDraw
    from wordscaper.vision import red_crossword as red

    frame = Image.new("RGB", (720, 1561), (34, 135, 92))
    draw = ImageDraw.Draw(frame)
    boxes = []
    for i, j in [(0,0), (1,0), (2,0), (1,1), (1,2)]:
        x, y = 64+i*74, 242+j*74
        draw.rectangle((x-34,y-34,x+33,y+33), fill=(40,123,224))
        boxes.append((x-34,y-34,68,68))
    for i in range(5):
        x, y = 64+i*74, 242+7*74
        draw.rectangle((x-34,y-34,x+33,y+33), fill=(156,223,184), outline="black", width=4)
        draw.ellipse((x-25,y-25,x+25,y+25), fill=(245,166,8))
    layout = red.red_layout(frame, boxes=boxes, timed=False)
    assert sorted(slot.length for slot in layout.slots) == [3, 3, 5]
    _, faces = red.refresh_red_layout(frame, layout)
    assert list(faces.values()).count(False) == 5
    # A gold HUD icon or an obscured outline cannot justify a swipe.
    draw.rectangle((x-36,y-36,x+36,y+36), fill=(34,135,92))
    draw.ellipse((x-25,y-25,x+25,y+25), fill=(245,166,8))
    assert not red._coin_blank(np.asarray(frame), x, y, 68)
    assert len(red.red_tile_faces(frame, layout)) == 9
