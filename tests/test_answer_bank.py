from pathlib import Path

from wordscaper.models import Cell, GridLayout, Tile, build_slots
from wordscaper.solver.answer_bank import completed_slot_words, match_answer_bank
from wordscaper.solver.csp import solve_crossword
from wordscaper.solver.lexicon import Lexicon
from wordscaper.device.runner import consensus_words, word_slot_options


def level_16_layout():
    occupied = {
        Cell(0, 2),
        Cell(1, 2),
        Cell(2, 0), Cell(2, 1), Cell(2, 2),
        Cell(2, 4), Cell(2, 5), Cell(2, 6), Cell(2, 7),
        Cell(3, 1), Cell(3, 5), Cell(3, 7),
        Cell(4, 1), Cell(4, 2), Cell(4, 3), Cell(4, 4), Cell(4, 5), Cell(4, 7),
        Cell(5, 5), Cell(5, 7),
    }
    filled_letters = {
        Cell(2, 1): "I",
        Cell(2, 4): "T",
        Cell(2, 5): "H",
        Cell(2, 6): "I",
        Cell(2, 7): "S",
        Cell(3, 1): "T",
        Cell(3, 5): "I",
        Cell(4, 1): "S",
        Cell(4, 2): "I",
        Cell(4, 3): "G",
        Cell(4, 4): "H",
        Cell(4, 5): "T",
        Cell(5, 5): "S",
    }
    tiles = {
        cell: Tile(
            cell, cell.col * 100, cell.row * 100, 90, 90,
            filled=cell in filled_letters,
            letter=filled_letters.get(cell),
        )
        for cell in occupied
    }
    return GridLayout(6, 8, tiles, build_slots(occupied))


def test_level_16_answer_bank_matches_wheel_shape_and_filled_words():
    layout = level_16_layout()
    match = match_answer_bank(
        layout,
        "GHIST",
        Path("data/wordscapes_answers.json"),
    )

    assert match is not None
    assert match["level"] == 16
    assert match["pack"] == "Pine 4"
    assert set(match["answers"]) == {
        "HIT", "ITS", "SIT", "HITS", "SIGH", "THIS", "SIGHT"
    }
    assert completed_slot_words(layout) == {"ITS", "THIS", "SIGHT", "HITS"}


def test_level_16_solver_resolves_words_even_when_two_slots_can_swap():
    layout = level_16_layout()
    match = match_answer_bank(
        layout,
        "GHIST",
        Path("data/wordscapes_answers.json"),
    )
    assert match is not None

    result = solve_crossword(
        layout,
        "GHIST",
        Lexicon(match["answers"]),
        max_solutions=100,
    )

    assert len(result.solutions) == 2
    assert not result.truncated
    assert consensus_words(result.solutions) == set(match["answers"])
    options = word_slot_options(result.solutions)
    assert options["HIT"] == {"A3.1", "D3.1"}
    assert options["SIT"] == {"A3.1", "D3.1"}
    assert options["SIGH"] == {"D8.1"}


def test_level_16_answer_bank_still_matches_after_one_more_word_is_filled():
    layout = level_16_layout()
    extra_letters = {
        Cell(3, 7): "I",
        Cell(4, 7): "G",
        Cell(5, 7): "H",
    }
    for cell, letter in extra_letters.items():
        tile = layout.tiles[cell]
        layout.tiles[cell] = Tile(
            tile.cell, tile.x, tile.y, tile.width, tile.height,
            filled=True, letter=letter,
        )

    match = match_answer_bank(
        layout,
        "GHIST",
        Path("data/wordscapes_answers.json"),
    )

    assert match is not None

def level_16_after_sigh_layout():
    occupied = {
        Cell(2, 1), Cell(2, 2), Cell(2, 3),
        Cell(1, 2), Cell(3, 2),
    }
    tiles = {
        cell: Tile(
            cell, cell.col * 100, cell.row * 100, 90, 90,
            filled=cell == Cell(2, 2),
            letter="I" if cell == Cell(2, 2) else None,
        )
        for cell in occupied
    }
    return GridLayout(4, 4, tiles, build_slots(occupied))


def test_level_16_partial_board_matches_progress_signature():
    layout = level_16_after_sigh_layout()
    match = match_answer_bank(
        layout,
        "GHIST",
        Path("data/wordscapes_answers.json"),
    )

    assert match is not None
    assert match["id"] == "wordscapes-level-16-pine-4"
    assert match["remaining_answers"] == ["HIT", "SIT"]
    assert match["answers"] == [
        "HIT", "ITS", "SIT", "HITS", "SIGH", "THIS", "SIGHT"
    ]


def test_level_16_partial_board_leaves_only_hit_and_sit():
    layout = level_16_after_sigh_layout()
    match = match_answer_bank(
        layout,
        "GHIST",
        Path("data/wordscapes_answers.json"),
    )
    assert match is not None

    result = solve_crossword(
        layout,
        "GHIST",
        Lexicon(match["remaining_answers"]),
        max_solutions=20,
    )

    assert len(result.solutions) == 2
    assert consensus_words(result.solutions) == {"HIT", "SIT"}
    assert word_slot_options(result.solutions)["HIT"] == {"A3.1", "D3.1"}

def test_level_17_inprt_variant_matches_and_resolves_all_entries():
    occupied = {Cell(r, c) for r, c in (
        (0,6), (1,0), (1,1), (1,2), (1,3), (1,4), (1,6),
        (2,0), (2,4), (2,5), (2,6), (3,0), (3,1), (3,2),
        (3,4), (4,2), (4,4), (5,2),
    )}
    fixed = {Cell(1, c): ch for c, ch in enumerate("PRINT")}
    fixed.update({Cell(2,4): "R", Cell(3,4): "I", Cell(4,4): "P"})
    tiles = {
        cell: Tile(cell, cell.col * 100, cell.row * 100, 90, 90,
                   filled=cell in fixed, letter=fixed.get(cell))
        for cell in occupied
    }
    layout = GridLayout(6, 7, tiles, build_slots(occupied))
    match = match_answer_bank(layout, "INPRT", Path("data/wordscapes_answers.json"))
    assert match is not None and match["level"] == 17
    result = solve_crossword(layout, "INPRT", Lexicon(match["answers"]))
    assert result.solutions == [{
        "A2.1": "PRINT", "A3.1": "RIP", "A4.1": "TIN",
        "D1.1": "PIT", "D3.1": "NIP", "D5.1": "TRIP", "D7.1": "TIP",
    }]
    assert consensus_words(result.solutions) - completed_slot_words(layout) == {
        "NIP", "PIT", "RIP", "TIN", "TIP"
    }


def test_inprt_after_nip_recovers_only_the_blank_spur():
    from dataclasses import replace
    from wordscaper.vision.analyze import _recover_extra_tile

    path = Path("data/wordscapes_answers.json")
    rows = ("......_", "DRINT._", "_...R__", "__N.I..", "..I.D..", "..D_...")
    tiles = {}
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch != ".":
                cell = Cell(r, c)
                tiles[cell] = Tile(cell, c*100, r*100, 90, 90,
                                   filled=ch != "_", letter=None if ch == "_" else ch)
    raw = GridLayout(6, 7, tiles, build_slots(tiles))

    def recover(level=17, active=None):
        return _recover_extra_tile(raw, "INPRT", level, path, active, 100)

    fixed, match, result, corrections, extra = recover()
    assert extra == Cell(5, 3) and fixed.occupied_count == 18
    assert len(corrections) == 3 and len(result.solutions) == 1
    assert completed_slot_words(fixed) == {"PRINT", "TRIP", "NIP"}
    assert consensus_words(result.solutions) - completed_slot_words(fixed) == {
        "PIT", "RIP", "TIN", "TIP"
    }
    assert raw.occupied_count == 19 and tiles[Cell(5, 2)].letter == "D"
    assert recover(None, match) is not None
    assert recover(18) is None and recover(None) is None
    tiles[extra] = replace(tiles[extra], filled=True)
    assert recover() is None
    tiles[extra] = replace(tiles[extra], filled=False, letter="P")
    assert recover() is None



def test_after_pit_shifted_grid_needs_confirmed_word_or_green_column():
    from unittest.mock import patch
    from wordscaper.vision.analyze import _recover_extra_tile

    rows = ("....._", "RINT._", ".._R__", "_N.I..", ".I.D..", ".P....")
    tiles = {}
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch != ".":
                cell = Cell(r, c)
                tiles[cell] = Tile(cell, 100 + c*100, 200 + r*100, 90, 90,
                                   filled=ch != "_", letter=None if ch == "_" else ch)
    raw = GridLayout(6, 6, tiles, build_slots(tiles))
    active = {"id": "wordscapes-level-17-pine-5-inprt"}

    def recover(bank=None, verified=()):
        return _recover_extra_tile(raw, "INPRT", 17, Path("data/wordscapes_answers.json"),
                                   bank, 100, image=object(), verified=verified)

    with patch("wordscaper.vision.analyze._is_green_filled_tile", return_value=False) as green:
        assert recover() is None
        assert recover(active, {"NIP"}) is None
        repaired = recover(active, {"PIT"})
        green.return_value = True
        assert recover() is not None
        assert green.call_args.args[1] == 45

    fixed, match, result, changes, extra = repaired
    assert extra == Cell(2, 3) and fixed.occupied_count == 18
    assert all(c == t.cell for c, t in fixed.tiles.items())
    assert completed_slot_words(fixed) == {"PRINT", "TRIP", "NIP", "PIT"}
    assert consensus_words(result.solutions) - completed_slot_words(fixed) == {
        "RIP", "TIN", "TIP"
    }
    assert raw.occupied_count == 16



def test_after_tin_projects_visible_slots_without_resubmitting_rip():
    from dataclasses import replace
    from wordscaper.vision.analyze import _project_known_slots

    path = Path("data/wordscapes_answers.json")
    rows = (".._", "T._", "RID", "I..", "D..")
    tiles = {}
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch != ".":
                cell = Cell(r, c)
                tiles[cell] = Tile(cell, 400 + c*100, 200 + r*100, 90, 90,
                                   filled=ch != "_", letter=None if ch == "_" else ch)
    raw = GridLayout(5, 3, tiles, build_slots(tiles))
    active = {"id": "wordscapes-level-17-pine-5-inprt"}
    for level, bank in [(17, None), (None, active), (None, None)]:
        scan = replace(raw, tiles=dict(tiles))
        match, result, corrections, scan = _project_known_slots(scan, "INPRT", level, path, bank, 100)
        assert match["level"] == 17 and len(corrections) == 2
        assert result.solutions == [{"A3.1": "RIP", "D1.1": "TRIP", "D3.1": "TIP"}]
        assert consensus_words(result.solutions) - completed_slot_words(scan) == {"TIP"}
        assert scan.occupied_count == 8 and scan.tiles[Cell(0, 2)].center == (645, 245)
    assert _project_known_slots(raw, "INPRT", 18, path, active, 100) is None
    assert _project_known_slots(raw, "INPRT", 17, path, active, 0) is None
    tiles[Cell(1, 0)] = replace(tiles[Cell(1, 0)], letter="N")
    assert _project_known_slots(raw, "INPRT", 17, path, active, 100) is None

def test_level_18_blend_variant_after_den():
    rows = ("..BLEND.", ".._...E.", ".._.__N_", "___._...", "._.._...", "._......")
    tiles = {}
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch != ".":
                cell = Cell(r, c)
                tiles[cell] = Tile(cell, c*80, r*80, 75, 75,
                                   filled=ch != "_", letter=None if ch == "_" else ch)
    layout = GridLayout(6, 8, tiles, build_slots(tiles))
    path = Path("data/wordscapes_answers.json")
    assert layout.occupied_count == 19
    assert match_answer_bank(layout, "BLAND", path) is None
    match = match_answer_bank(layout, "BDELN", path)
    assert match and match["level"] == 18
    result = solve_crossword(layout, "BDELN", Lexicon(match["answers"]))
    assert result.solutions == [{
        "A1.1": "BLEND", "A3.1": "LEND", "A4.1": "BED",
        "D2.1": "END", "D3.1": "BLED", "D5.1": "LED", "D7.1": "DEN",
    }]
    assert consensus_words(result.solutions) - completed_slot_words(layout) == {
        "BED", "END", "LED", "BLED", "LEND"
    }


def test_shifted_blend_board_requires_two_anchors_and_consistent_crossings():
    from dataclasses import replace

    rows = ("...BLEND.", "..._...E.", "..._.__N_", ".___._...", ".._.._...", ".._......")
    tiles = {}
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch != ".":
                cell = Cell(r, c)
                tiles[cell] = Tile(cell, c*75, r*75, 70, 70,
                                   filled=ch != "_", letter=None if ch == "_" else ch)
    layout = GridLayout(6, 9, tiles, build_slots(tiles))
    path = Path("data/wordscapes_answers.json")
    match = match_answer_bank(layout, "BDELN", path)
    assert match and match["level"] == 18
    crossing = Cell(2, 3)
    tiles[crossing] = replace(tiles[crossing], letter="N")
    assert match_answer_bank(layout, "BDELN", path) is None
    tiles[crossing] = replace(tiles[crossing], letter=None)
    tiles[Cell(2, 7)] = replace(tiles[Cell(2, 7)], filled=False, letter=None)
    assert match_answer_bank(layout, "BDELN", path) is None


def test_after_bed_recovers_cropped_column_and_animated_crossing():
    import numpy as np
    from wordscaper.vision.analyze import _recover_extra_tile, _recover_animated_crossings

    rows = (".BLEND.", ".L...E.", ".E.LEND", "E_._...", "_.._...", "_......")
    tiles = {}
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch != ".":
                cell = Cell(r, c)
                tiles[cell] = Tile(cell, 107 + 86*c, 278 + 86*r, 80, 80,
                                   filled=ch != "_", letter=None if ch == "_" else ch)
    raw = GridLayout(6, 7, tiles, build_slots(tiles))
    image = np.zeros((1561, 720, 3), dtype=np.uint8)
    image[535:615, 21:101] = (20, 205, 20)
    image[538:610, 198:218] = (20, 205, 20)
    fixed, match, result, _, _ = _recover_extra_tile(
        raw, "BDELN", 10, Path("data/wordscapes_answers.json"), None, 100, image=image
    )
    assert match["level"] == 18 and fixed.occupied_count == 19
    _recover_animated_crossings(np.zeros_like(image), fixed, result.solutions[0])
    assert not fixed.tiles[Cell(3, 2)].filled
    _recover_animated_crossings(image, fixed, result.solutions[0])
    assert completed_slot_words(fixed) == {"BLED", "BLEND", "BED", "DEN", "LEND"}
    assert consensus_words(result.solutions) - completed_slot_words(fixed) == {"END", "LED"}


def test_after_end_recovers_green_tiles_and_ignores_forest_highlight():
    import numpy as np
    from wordscaper.vision.analyze import _project_known_slots

    # The detector saw the right side of BLEND plus a false tile above LEND.
    tiles = {}
    for r, row in enumerate(("END.", "_.E.", "LEND", "_...", "_...")):
        for c, ch in enumerate(row):
            if ch != ".":
                cell = Cell(r, c)
                tiles[cell] = Tile(cell, 363 + 86*c, 278 + 86*r, 82, 82,
                                   filled=ch != "_", letter=None if ch == "_" else ch)
    raw = GridLayout(5, 4, tiles, build_slots(tiles))
    image = np.zeros((1561, 720, 3), dtype=np.uint8)
    for r, row in enumerate(("..BLEND.", "..L...E.", "..E.LEND", "BED._...", ".N.._...", ".D......")):
        for c, ch in enumerate(row):
            if ch != ".":
                x, y = 60 + c*86, 319 + r*86
                image[y-39:y+39, x-39:x+39] = (20, 205, 20) if ch != "_" else (210, 210, 210)

    def recover(level):
        return _project_known_slots(raw, "BDELN", level, Path("data/wordscapes_answers.json"),
                                    None, 100, image=image)

    for level in (None, 10, 18):
        match, result, _, fixed = recover(level)
        assert match["level"] == 18 and fixed.occupied_count == 19
        assert Cell(1, 4) not in fixed.tiles
        assert consensus_words(result.solutions) - completed_slot_words(fixed) == {"LED"}
        assert fixed.tiles[Cell(4, 4)].center == raw.tiles[Cell(4, 0)].center
    image[530:620, 15:105] = 0
    assert recover(None) is None


def test_level_19_one_start_and_cropped_resume():
    import numpy as np
    from types import SimpleNamespace
    from unittest.mock import Mock, patch
    from PIL import Image
    from wordscaper.device import runner
    from wordscaper.vision.analyze import _project_known_slots

    path = Path("data/wordscapes_answers.json")
    rows = (".......C", "..C....A", "..L....L", "CLAM.AIM", "..I..I..", "..MAIL..")
    wheel = [SimpleNamespace(letter=ch, center=(120+110*i, 1100))
             for i, ch in enumerate("ACILM")]
    for resume in (False, True):
        pixels = np.zeros((1561, 720, 3), dtype=np.uint8)
        for glyph in wheel:
            x, y = glyph.center
            pixels[y-40:y+40, x-40:x] = 235
        tiles = {}
        for r, row in enumerate(rows):
            for c, ch in enumerate(row):
                if ch == ".":
                    continue
                x, y = 20+85*c, 270+85*r
                green = resume and (c == 2 or (r == 3 and c < 4))
                pixels[y:y+80, x:x+80] = (15, 205, 15) if green else (185, 220, 215)
                if resume and c < 4:
                    continue
                cell = Cell(r, c-4 if resume else c)
                tiles[cell] = Tile(cell, x, y, 80, 80)
        layout = GridLayout(6, 4 if resume else 8, tiles, build_slots(tiles))
        if resume:
            assert len(tiles) == 9
            match, result, _, layout = _project_known_slots(
                layout, "ACILM", 17, path, None, 100, image=pixels)
            assert completed_slot_words(layout) == {"CLAM", "CLAIM"}
        else:
            match = match_answer_bank(layout, "ACILM", path)
            result = solve_crossword(layout, "ACILM", Lexicon(match["answers"]))
        assert match["level"] == 19 and len(result.solutions) == 1
        report = dict(level=None, letters="ACILM", grid=layout.to_dict(),
                      solutions=result.solutions, answer_bank_match=match)
        native = Mock()
        native.capture.side_effect = lambda: Image.fromarray(pixels.copy())
        keys = Mock()
        keys.wait_to_start.side_effect = [True, False]
        args = SimpleNamespace(dictionary=path, answer_bank=path, max_words=0,
                               max_solutions=100, tesseract_cmd=None)
        entered = []
        # Perpetual mode now continues automatically. Simulate F12 once
        # the final fill is recorded so this single-board replay terminates.
        def pause_when_done(stop):
            if all(t.filled for t in layout.tiles.values()):
                raise runner.PauseRequested()
        keys.guard.side_effect = pause_when_done

        def confirm(device, before, bgr, grid, candidates, **kwargs):
            slot, = candidates
            word = result.solutions[0][slot.slot_id]
            assert word not in entered
            entered.append(word)
            for cell in slot.cells:
                t = grid.tiles[cell]
                pixels[t.y:t.y+80, t.x:t.x+80] = (15, 205, 15)
            return native.capture(), dict(accepted=True, matched_slot_ids=[slot.slot_id], checks={})

        import tempfile
        with tempfile.TemporaryDirectory() as directory, patch.multiple(
            runner, DIAGNOSTICS=Path(directory), Hotkeys=Mock(return_value=keys),
            pil_to_bgr=np.asarray, completion_level=Mock(return_value=None),
            detect_level_button=Mock(return_value=SimpleNamespace(level=21)),
            open_level_if_visible=Mock(side_effect=lambda device,frame,**kw:(frame,None)),
            analyze_image=Mock(return_value=(report, layout, wheel)),
            save_swipe_path=Mock(), wait_for_any_slot_confirmation=confirm,
        ), patch.object(runner.time, "sleep"):
            runner.run_interactive(native, args, SimpleNamespace(is_set=Mock(side_effect=[False]*12+[True]*3)))
            assert runner.analyze_image.call_count == 1
            assert keys.wait_to_start.call_count == 2
            assert native.swipe_points.call_count == (4 if resume else 6)
            assert set(entered) == set(match["answers"]) - ({"CLAIM", "CLAM"} if resume else set())
            assert all(t.filled for t in layout.tiles.values())
            assert not runner._same_play_surface(pixels, np.zeros_like(pixels), wheel, layout)


def test_catalog_levels_and_letter_multiplicities():
    from collections import Counter
    from wordscaper.solver.answer_bank import load_answer_bank

    entries = load_answer_bank(Path("data/wordscapes_answers.json"))
    assert set(range(1, 5001)) <= {entry["level"] for entry in entries}
    assert len({entry["id"] for entry in entries}) == len(entries)
    for entry in entries:
        words = entry["answers"]
        assert words and len(set(words)) == len(words)
        assert sorted(map(len, words)) == sorted(entry["slot_lengths"])
        for word in words:
            assert word.isalpha() and word.isupper()
            assert not (Counter(word) - Counter(entry["wheel"]))
        if entry.get("catalog") and entry.get("tile_count") is not None:
            assert max(map(len, words)) <= entry["tile_count"] <= sum(map(len, words))
        elif entry.get("catalog"):
            # Bulk word lists do not provide a verified occupied tile count.
            assert "puzzlegamemaster.com" in entry["source"]


def test_level_20_catalog_requires_consistent_crossings():
    from dataclasses import replace

    rows = ("......H.", "S.S...A.", "ASH.CASH", "C.A..S..", "K.CASK..", "..K.....")
    path = Path("data/wordscapes_answers.json")
    tiles = {}
    for r, row in enumerate(rows):
        for c, ch in enumerate(row):
            if ch != ".":
                cell = Cell(r, c)
                tiles[cell] = Tile(cell, 80*c, 80*r, 75, 75)
    layout = GridLayout(6, 8, tiles, build_slots(tiles))
    match = match_answer_bank(layout, "SHACK", path)
    assert match and match["level"] == 20
    result = solve_crossword(layout, "SHACK", Lexicon(match["answers"]))
    assert consensus_words(result.solutions) == {"ASH", "ASK", "HAS", "CASH", "CASK", "SACK", "SHACK"}
    assert match_answer_bank(layout, "SHAKE", path) is None
    tiles[Cell(2, 2)] = replace(tiles[Cell(2, 2)], letter="K")
    assert match_answer_bank(layout, "SHACK", path) is None

def test_level_22_repairs_v_and_spurious_bottom_tile():
    from dataclasses import replace
    from wordscaper.vision.analyze import _repair_catalog_scan
    from wordscaper.vision.wheel import WheelLetter
    from wordscaper.device.runner import build_wheel_path

    rows = [[7], [7], [5, 6, 7], [0, 1, 2, 5, 7], [2, 5], [2, 3, 4, 5, 6], [4]]
    tiles = {Cell(r, c): Tile(Cell(r, c), c*80, r*80, 75, 75)
             for r, cols in enumerate(rows) for c in cols}
    layout = GridLayout(7, 8, tiles, build_slots(tiles))
    wheel = [WheelLetter(ch, 130+100*i, 1100, 50, 80) for i, ch in enumerate("EHINV")]
    path = Path("data/wordscapes_answers.json")
    fixed, glyphs, match, result, extra, change = _repair_catalog_scan(layout, wheel, 22, path, 100)
    assert match["level"] == 22 and change == ("V", "W")
    assert extra == Cell(6, 4) and fixed.occupied_count == 17
    assert build_wheel_path("WHINE", glyphs)[0] == wheel[-1].center
    assert result.solutions == [{"A3.1": "WIN", "A4.1": "HEN", "A6.1": "WHINE",
                                 "D3.1": "NEW", "D6.1": "WHEN", "D8.1": "WINE"}]
    assert _repair_catalog_scan(layout, wheel, 21, path, 100) is None
    assert _repair_catalog_scan(layout, wheel, None, path, 100) is None
    assert _repair_catalog_scan(layout, glyphs, None, path, 100) is not None
    assert _repair_catalog_scan(fixed, wheel, 22, path, 100) is not None
    tiles[extra] = replace(tiles[extra], filled=True)
    assert _repair_catalog_scan(layout, wheel, 22, path, 100) is None


def test_level_22_extra_a_and_extended_bottom_row():
    from dataclasses import replace
    from wordscaper.vision.analyze import _repair_catalog_scan
    from wordscaper.vision.wheel import WheelLetter
    from wordscaper.device.runner import build_wheel_path

    rows = [[7], [7], [5, 6, 7], [0, 1, 2, 5, 7], [2, 5], [1, 2, 3, 4, 5, 6]]
    tiles = {Cell(r, c): Tile(Cell(r, c), c*80, r*80, 75, 75)
             for r, cols in enumerate(rows) for c in cols}
    layout = GridLayout(6, 8, tiles, build_slots(tiles))
    wheel = [WheelLetter(ch, x-20, y-40, 40, 80) for ch, x, y in [
        ("E", 360, 1026), ("H", 218, 1134), ("I", 272, 1303), ("N", 448, 1303),
        ("A", 480, 1134), ("V", 528, 1134)]]
    path = Path("data/wordscapes_answers.json")
    fixed, glyphs, match, result, extra, change = _repair_catalog_scan(layout, wheel, 22, path, 100)
    assert extra == Cell(5, 1) and change == ("AV", "W")
    assert len(glyphs) == 5 and match["level"] == 22
    assert result.solutions[0]["A6.1"] == "WHINE"
    x, y = build_wheel_path("WHINE", glyphs)[0]
    assert abs(x-504) < 5 and abs(y-1134) < 5
    wheel[-2] = replace(wheel[-2], x=340, y=1140)
    wheel[-1] = replace(wheel[-1], x=484)
    assert _repair_catalog_scan(layout, wheel, 22, path, 100)[1][-1].center == (504, 1134)
    wheel[-1] = replace(wheel[-1], x=340)
    assert _repair_catalog_scan(layout, wheel, 22, path, 100) is None


def test_level_23_catalog_repairs_endpoint_with_ambiguous_positions():
    from wordscaper.vision.analyze import _repair_catalog_scan
    from wordscaper.vision.wheel import WheelLetter

    rows = ("...#####", "...#..#.", "####..#.",
            "..#..#..", "..#..#..", ".#####..")
    cells = {Cell(r, c) for r, row in enumerate(rows)
             for c, value in enumerate(row) if value == "#"}
    revealed = {Cell(0, 3): "D", Cell(3, 5): "L", Cell(5, 2): "L"}
    tiles = {c: Tile(c, c.col * 100, c.row * 100, 90, 90,
                     letter=revealed.get(c)) for c in cells}
    layout = GridLayout(6, 8, tiles, build_slots(cells))
    wheel = [WheelLetter(ch, 130+100*i, 1100, 50, 80)
             for i, ch in enumerate("ADILY")]
    path = Path("data/wordscapes_answers.json")
    recovered = _repair_catalog_scan(layout, wheel, 23, path, 25)
    assert recovered is not None
    fixed, _, match, result, extra, _ = recovered
    assert extra == Cell(5, 1)
    assert fixed.occupied_count == 20
    assert match["level"] == 23
    assert len(result.solutions) == 2
    assert not result.truncated
    assert consensus_words(result.solutions) == {
        "DAY", "LAD", "LID", "DIAL", "LADY", "LAID", "DAILY"
    }
    assert len(word_slot_options(result.solutions)["LAD"]) == 2
    assert _repair_catalog_scan(layout, wheel, 23, path, 1) is None


def test_level_23_two_water_droplet_false_cells():
    from wordscaper.vision.analyze import _repair_catalog_scan
    from wordscaper.vision.wheel import WheelLetter

    rows = ("...#####", "...#..#.", "####..#.",
            "..#..#..", "..#..#..", ".#####..", "....#...")
    cells = {Cell(r, c) for r, row in enumerate(rows)
             for c, value in enumerate(row) if value == "#"}
    revealed = {Cell(0, 3): "D", Cell(3, 5): "L", Cell(5, 2): "L"}
    tiles = {c: Tile(c, c.col * 85, c.row * 85, 80, 80,
                     letter=revealed.get(c)) for c in cells}
    layout = GridLayout(7, 8, tiles, build_slots(cells))
    wheel = [WheelLetter(ch, 130+100*i, 1100, 50, 80)
             for i, ch in enumerate("ADILY")]
    path = Path("data/wordscapes_answers.json")
    fixed, _, match, result, extras, _ = _repair_catalog_scan(
        layout, wheel, 23, path, 25
    )
    assert set(extras) == {Cell(5, 1), Cell(6, 4)}
    assert fixed.occupied_count == 20
    assert match["level"] == 23
    assert len(result.solutions) == 2
    assert consensus_words(result.solutions) == set(match["answers"])
    assert _repair_catalog_scan(layout, wheel, 24, path, 25) is None


def test_square_outline_support_distinguishes_solid_square_from_round_highlight():
    import cv2
    import numpy as np
    from wordscaper.vision.analyze import _square_outline_supported

    tile = Tile(Cell(0, 0), 60, 60, 80, 80, filled=True)
    image = np.full((200, 200, 3), (30, 80, 30), np.uint8)
    cv2.rectangle(image, (60, 60), (139, 139), (30, 220, 30), -1)
    assert _square_outline_supported(image, tile)
    image[:] = (30, 80, 30)
    cv2.circle(image, (100, 100), 30, (30, 220, 30), -1)
    assert not _square_outline_supported(image, tile)


def test_level_25_recovers_missing_endpoint_with_catalog_and_pixel_evidence():
    import cv2
    import numpy as np
    from wordscaper.vision.analyze import _near_catalog_entry, _repair_missing_catalog_tile

    # A synthetic 15-cell fill with the same 14-cell / five-slot failure
    # signature as the live log. The actual screenshot is not required.
    rows = ("...S..", "...E..", "..WEEK", "..E...",
            "SKEW..", "E.K...", "W.S...")
    missing = Cell(6,2)
    all_cells = {Cell(r,c) for r,row in enumerate(rows)
                 for c,ch in enumerate(row) if ch != "."}
    image = np.full((1561,720,3), 30, np.uint8)
    def tile_for(c):
        return Tile(c, 80+c.col*80, 200+c.row*80, 74,74)
    for cell in all_cells:
        t = tile_for(cell)
        cv2.rectangle(image,(t.x,t.y),(t.x+t.width-1,t.y+t.height-1),
                      (220,220,220),-1)
    tiles = {c:tile_for(c) for c in all_cells if c != missing}
    layout = GridLayout(7,6,tiles,build_slots(tiles))
    path = Path("data/wordscapes_answers.json")
    assert layout.occupied_count == 14
    assert sorted(s.length for s in layout.slots) == [3,3,4,4,4]
    entry = _near_catalog_entry(layout,"EEKSW",25,path)
    assert entry["answers"] == ["SEE","SEW","SKEW","WEEK","WEEKS"]
    assert _near_catalog_entry(layout,"EEKSW",26,path) is None
    fixed,result,cell = _repair_missing_catalog_tile(layout,"EEKSW",entry,100,image=image)
    assert cell == missing
    assert fixed.occupied_count == 15
    assert consensus_words(result.solutions) == set(entry["answers"])
    t = tile_for(missing)
    image[t.y:t.y+t.height,t.x:t.x+t.width] = 30
    assert _repair_missing_catalog_tile(layout,"EEKSW",entry,100,image=image) is None


def test_level_25_a_for_w_repaired_by_exact_catalog_crossings():
    from wordscaper.vision.analyze import _catalog_wheel_mismatch, _repair_catalog_wheel
    from wordscaper.vision.wheel import WheelLetter

    rows = ("...S..", "...E..", "..WEEK", "..E...",
            "SKEW..", "E.K...", "W.S...")
    cells = {Cell(r,c) for r,row in enumerate(rows)
             for c,ch in enumerate(row) if ch != "."}
    tiles = {c: Tile(c,80*c.col,80*c.row,74,74) for c in cells}
    layout = GridLayout(7,6,tiles,build_slots(tiles))
    path = Path("data/wordscapes_answers.json")
    wheel = [WheelLetter(ch,100+i*80,1000,60,80) for i,ch in enumerate("AEEKS")]
    hint = _catalog_wheel_mismatch(layout,"AEEKS",25,path)
    assert hint is not None and hint[1:] == ("A","W")
    corrected,match,change = _repair_catalog_wheel(layout,wheel,hint,path,100)
    assert change == ("A","W")
    assert corrected[0].center == wheel[0].center
    assert "".join(sorted(g.letter for g in corrected)) == "EEKSW"
    assert match["level"] == 25
    assert _catalog_wheel_mismatch(layout,"AEEKS",26,path) is None
    tiles.pop(Cell(6,2))
    cropped = GridLayout(7,6,tiles,build_slots(tiles))
    assert _catalog_wheel_mismatch(cropped,"AEEKS",25,path) is not None
    assert _repair_catalog_wheel(cropped,wheel,hint,path,100) is None

