"""Synthetic devices only. No taps, USB or real-time waits."""
from dataclasses import replace
from unittest.mock import Mock, patch
import numpy as np
import pytest

from test_red_batch import two_rows
from test_cyan_numbered_crossword import sample, TOP
from wordscaper.device import red_play as play
from wordscaper.device.reliability import Session, save_verified, supplements, unique_missing
from wordscaper.solver.lexicon import Lexicon
from wordscaper.vision import red_crossword as vision


def test_handoff_retains_attempts_without_confusing_preview_with_success():
    session = Session()
    words = ("BEADED", "BADE", "BEAD", "DEAD")
    board = session.board(449, "ABDDEE", words)
    board.sent("BEADED", 1, "unknown")
    board.sent("BADE", 1, "mismatch")
    board.sent("BEAD", 2, "match")
    assert [board.status(w) for w in words] == [
        "submitted", "retry required", "preview verified", "unattempted"]
    assert board.last_untried() == "DEAD"
    state = play.RedPlayState(session=session)
    state.reset()
    session.board(449, "BEADED", words).restore(state.attempts, state.confirmed)
    assert not state.confirmed and state.attempts["BEAD"] == 2
    board.confirmed.add("BEAD")
    board.restore(state.attempts, state.confirmed)
    assert state.confirmed == {"BEAD"}
    assert session.board(450, "ABDDEE", words).attempts == {}
    assert session.board(449, "ABDEEE", words).attempts == {}


@pytest.mark.parametrize("color", [(52,102,224), (47,104,228)])
def test_white_theme_blues(color):
    frame = sample(TOP, color=color)
    layout = vision.red_layout(frame, timed=False)
    assert len(layout.tiles) == 7
    assert sum(vision.red_tile_faces(frame,layout).values()) == 3


def test_calibration_rejects_a_different_board_color():
    cells = list(vision.red_layout(sample(),timed=True).tiles.values())
    frame = sample(TOP,color=(215,35,175))
    assert len(vision.calibrated_fills(frame,cells,[(214,36,173)])) == 3
    assert not vision.calibrated_fills(frame,cells,[(20,105,230)])


def test_deadlines_do_not_restart_on_internal_rescan():
    s = Session()
    assert s.next_stage(4) == 0
    assert s.next_stage(5) == 5
    assert s.next_stage(7,True) == 45
    assert s.next_stage(9,True) == 0
    assert s.next_stage(90) == 90
    assert s.next_stage(91) == 0
    assert s.next_stage(125) == 120
    assert s.next_stage(181) == 180
    s.progress()
    assert s.stage == 0


def test_supplements_require_exact_crossings_and_legal_inventory(tmp_path):
    lexicon = Lexicon(["DEAD","DEED","DAD","EEL"])
    assert not unique_missing(lexicon,"ABDDEE","D__D",set())
    assert not unique_missing(lexicon,"ABDDEE","D__",set())
    assert unique_missing(lexicon,"ABDDEE","D_AD",set()) == "DEAD"
    path = tmp_path/"local.jsonl"
    path.write_text('bad row\n[449,"ABDDEE","EEL"]\n')
    save_verified(path,449,"ABDDEE","DEAD")
    assert supplements(path,lexicon) == {(449,"ABDDEE"):{"DEAD"}}


def test_hidden_final_answer_requires_live_identity_and_is_not_repeated():
    layout,_,_,frame,scan,wheel = two_rows()
    layout.tiles = {c:replace(t,filled=True) for c,t in layout.tiles.items()}
    words = ("CAT","ACT","TAC","ATC")
    scan = replace(scan,level=123,bank_status="matched",bank_answers=words)
    session = Session(stage=20)
    state = play.RedPlayState(session=session,scan=scan,level=123,layout=layout,
                              reference=np.asarray(frame),wheel=wheel)
    record = session.board(123,"ACT",words)
    for w in words[:-1]:
        record.sent(w,1,"match")
    device = Mock()
    device.capture.return_value = frame
    device.swipe_points.return_value = "match"
    def attempt():
        return play.try_last_unseen(device,frame,layout,state,guard=lambda:None,
            to_bgr=np.asarray,same_surface=lambda *a:True,
            build_path=lambda word,w:word,tesseract_cmd=None)
    with patch.object(play,"red_numbered_level",side_effect=[124,123]), \
         patch.object(play,"detect_wheel_letters",return_value=wheel):
        assert not attempt()
        assert attempt()
        assert not attempt()
    device.swipe_points.assert_called_once()
    assert device.swipe_points.call_args.kwargs["target"] == "ATC"
    assert not record.confirmed
