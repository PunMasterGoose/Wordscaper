from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import json

from wordscaper.solver.answer_bank import (
    IndexedAnswerBank, catalog_frequencies, entries_for_level,
    entries_for_wheel, load_answer_bank, match_answer_bank, near_catalog_entry,
)
from wordscaper.device.bank_first import exact_catalog_entry
from wordscaper.models import Cell, GridLayout, Tile, build_slots
from wordscaper.vision.analyze import _catalog_wheel_mismatch, _repair_catalog_scan
from scripts.import_answer_bank import parse_level


def test_extended_catalog_index_matches_linear_reference():
    bank = load_answer_bank(Path("data/wordscapes_answers.json"))
    assert len(bank) >= 5000
    assert isinstance(bank, IndexedAnswerBank)
    assert bank is load_answer_bank(Path("data/wordscapes_answers.json"))
    for level in (43, 2017, 3000, 4000, 5000):
        entries = entries_for_level(bank, level)
        assert entries == tuple(e for e in bank if e["level"] == level)
        assert entries
        entry = entries[0]
        wheel = entry["wheel"]
        assert entries_for_wheel(bank, wheel) == entries_for_wheel(list(bank), wheel)
        assert catalog_frequencies(bank, wheel) == catalog_frequencies(list(bank), wheel)
        glyphs = [SimpleNamespace(letter=letter) for letter in wheel]
        assert exact_catalog_entry(bank, level, glyphs) is entry
    last, = entries_for_level(bank, 5000)
    assert last["wheel"] == "CCHINOR"
    assert "CHRONIC" in last["answers"]


def test_unknown_count_cannot_drive_grid_or_wheel_repairs(tmp_path):
    path = tmp_path / "bank.json"
    path.write_text(json.dumps({"puzzles": [], "catalog": [
        [3200, "Test 1", "ANT", None, "ANT TAN"]
    ]}))
    bank = load_answer_bank(path)
    # Two actual intersecting slots, with no invented source tile count.
    cells = {Cell(0,0),Cell(0,1),Cell(0,2),Cell(1,2),Cell(2,2)}
    layout = GridLayout(3,3,{c:Tile(c,c.col*40,c.row*40,38,38) for c in cells},build_slots(cells))
    assert near_catalog_entry(bank,"ANT",layout,3200) is None
    assert _catalog_wheel_mismatch(layout,"AAT",3200,path) is None
    glyphs = [SimpleNamespace(letter=g) for g in "ANT"]
    assert _repair_catalog_scan(layout,glyphs,3200,path,10) is None
    # The live crossword itself is enough for a full assignment.
    assert match_answer_bank(layout,"ANT",path)["level"] == 3200
    assert exact_catalog_entry(bank,3200,glyphs)["tile_count"] is None


def test_import_parser_validates_level_and_repeated_letters():
    import html
    import pytest
    copy = "Wordscapes Level 5,000 Answers | Bask 8 | Aurora\nPan letters: C C H I N O R\n\nAnswers\n7 letters: CHRONIC\n\nBonus words\nCOIN"
    page = '<div class="pan-letters" aria-label="Pan Letters: C C H I N O R"></div>'
    page += '<span class="xw__cell"></span>'*7
    page += '<button data-copy-json="'+html.escape(json.dumps(copy),quote=True)+'"></button>'
    assert parse_level(page,5000) == [5000,"Bask 8","CCHINOR",7,"CHRONIC"]
    with pytest.raises(ValueError):
        parse_level(page,4999)
    with pytest.raises(ValueError):
        parse_level(page.replace("C C H I N O R","C H I N O R"),5000)


def test_duplicate_answer_sets_do_not_predict_wrong_next_level(tmp_path):
    path = tmp_path / "bank.json"
    path.write_text(json.dumps({"puzzles": [], "catalog": [
        [100, "Test 1", "ANT", 5, "ANT TAN"],
        [200, "Test 2", "ANT", None, "ANT TAN"],
    ]}))
    cells = {Cell(0,0),Cell(0,1),Cell(0,2),Cell(1,2),Cell(2,2)}
    layout = GridLayout(3,3,{c:Tile(c,c.col*40,c.row*40,38,38) for c in cells},build_slots(cells))
    match = match_answer_bank(layout,"ANT",path)
    assert match["level"] is None and match["possible_levels"] == [100,200]
    assert set(match["answers"]) == {"ANT","TAN"}
