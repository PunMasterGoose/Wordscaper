"""An unlabelled wheel arc must not hide a verified high-contrast puzzle."""
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from PIL import Image
from wordscaper.device import runner
from wordscaper.solver.answer_bank import load_answer_bank
from test_red_batch import two_rows


@pytest.mark.parametrize("verified", [True, False])
def test_blank_board_during_ambiguous_home_wait(tmp_path, verified):
    stop = Event()
    native = Mock()
    frame = Image.new("RGB", (720,1561), "white")
    native.capture.return_value = frame
    keys = Mock()
    keys.wait_to_start.return_value = True
    layout, _, _, _, _, wheel = two_rows()
    bootstrap = Mock(return_value=(layout, 451, wheel) if verified else None)

    def play(device, current, measured, state, **kwargs):
        assert state.level == 451 and state.wheel == wheel
        assert measured is layout
        stop.set()
        return True, current

    def wait(device, current, **kwargs):
        stop.set()
        return current

    solver = Mock(side_effect=play)
    dictionary = tmp_path / "words.txt"
    dictionary.write_text("CAT\n")
    args = SimpleNamespace(dictionary=dictionary, answer_bank=None, max_words=0,
                           max_solutions=25, tesseract_cmd=None)
    with patch.multiple(runner, DIAGNOSTICS=tmp_path,
            detect_circled_close=Mock(return_value=None), red_boxes=Mock(return_value=[]),
            red_timer=Mock(return_value=False), red_layout=Mock(return_value=None),
            special_screen_hints=Mock(return_value=(False,False)),
            word_drop_entry=Mock(return_value=None), word_drop_count=Mock(return_value=None),
            completion_level=Mock(return_value=None), level_screen_geometry_hint=Mock(return_value=True),
            detect_level_button=Mock(return_value=runner.LevelScreenProbe(waiting_for_label=True)),
            catalog_light_bootstrap=bootstrap, play_red_crossword=solver,
            clear_popups=Mock(side_effect=wait), wait_for_recovery=Mock(side_effect=lambda *a:stop.set())):
        runner.run_interactive(native,args,stop,controls=keys)
    bootstrap.assert_called_once()
    assert solver.call_count == int(verified)
    native.tap.assert_not_called()
    native.swipe_points.assert_not_called()


def test_white_three_catalog_fits_observed_slots():
    entry, = load_answer_bank("data/wordscapes_answers.json").by_level[451]
    assert entry["wheel"] == "CDEKTU"
    assert entry["tile_count"] in (33, None)
    assert sorted(map(len,entry["answers"])) == [3,3]+[4]*8+[6]
