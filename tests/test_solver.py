from wordscaper.models import Cell, GridLayout, Tile, build_slots
from wordscaper.solver.csp import solve_crossword, solve_with_ocr_recovery
from wordscaper.solver.lexicon import Lexicon


def level_five_layout():
    occupied = {
        Cell(0, 1), Cell(0, 3),
        Cell(1, 0), Cell(1, 1), Cell(1, 2), Cell(1, 3),
        Cell(2, 1), Cell(2, 3),
    }
    tiles = {cell: Tile(cell, cell.col * 100, cell.row * 100, 90, 90) for cell in occupied}
    return GridLayout(3, 4, tiles, build_slots(occupied))


def test_candidates_require_exact_length_and_letter_multiplicity():
    lexicon = Lexicon(["all", "law", "wall", "wawl", "walla", "llaw", "wll"])
    assert lexicon.candidates("ALLW", 3) == ["ALL", "LAW", "WLL"]
    assert lexicon.candidates("ALLW", 4) == ["LLAW", "WALL"]
    assert lexicon.candidates("ALLW", 5) == []


def test_crossword_intersections_find_level_five_fill():
    lexicon = Lexicon(["all", "law", "wall", "wawl", "awl", "wal", "waw"])
    result = solve_crossword(level_five_layout(), "ALLW", lexicon)
    assert result.solutions
    solution = result.solutions[0]
    assert set(solution.values()) == {"WALL", "LAW", "ALL"}
    assert solution == {"A2.1": "WALL", "D2.1": "LAW", "D4.1": "ALL"}


def test_slots_are_inferred_from_occupied_cells_not_level_template():
    layout = level_five_layout()
    assert sorted(slot.length for slot in layout.slots) == [3, 3, 4]
    assert {slot.direction for slot in layout.slots} == {"across", "down"}


def test_prefilled_green_letters_constrain_crossword_candidates():
    occupied = {
        Cell(0, 5), Cell(1, 5),
        Cell(2, 0), Cell(2, 3), Cell(2, 4), Cell(2, 5), Cell(2, 6),
        Cell(3, 0), Cell(3, 3), Cell(3, 5),
        Cell(4, 0), Cell(4, 1), Cell(4, 2), Cell(4, 3), Cell(4, 4),
    }
    filled_letters = {
        Cell(0, 5): "L",
        Cell(1, 5): "U",
        Cell(2, 5): "S",
        Cell(3, 5): "H",
    }
    tiles = {
        cell: Tile(
            cell, cell.col * 98, cell.row * 98, 90, 90,
            filled=cell in filled_letters,
            letter=filled_letters.get(cell),
        )
        for cell in occupied
    }
    layout = GridLayout(5, 7, tiles, build_slots(occupied))
    lexicon = Lexicon(["bush", "blush", "hub", "bus", "lush", "hubs", "slub"])
    result = solve_crossword(layout, "BHLUS", lexicon)

    assert result.solutions
    assert all(solution["D6.1"] == "LUSH" for solution in result.solutions)
    assert all(solution["A5.1"] == "BLUSH" for solution in result.solutions)

def test_prefilled_cells_still_require_full_wheel_letters():
    occupied = {Cell(0, col) for col in range(4)}
    tiles = {
        cell: Tile(
            cell,
            cell.col * 100,
            0,
            90,
            90,
            filled=cell.col in (0, 2),
            letter={0: "B", 2: "T"}.get(cell.col),
        )
        for cell in occupied
    }
    layout = GridLayout(1, 4, tiles, build_slots(occupied))
    lexicon = Lexicon(["bats", "bags", "bass", "bast"])

    incomplete = solve_crossword(layout, "AS", lexicon)
    assert not incomplete.solutions
    result = solve_crossword(layout, "BATS", lexicon)

    assert result.solutions == [{"A1.1": "BATS"}]
    assert result.candidates["A1.1"] == ["BATS"]


def test_prefilled_letters_still_respect_wheel_letter_multiplicity():
    occupied = {Cell(0, col) for col in range(4)}
    tiles = {
        cell: Tile(
            cell,
            cell.col * 100,
            0,
            90,
            90,
            filled=cell.col in (0, 1),
            letter={0: "B", 1: "A"}.get(cell.col),
        )
        for cell in occupied
    }
    layout = GridLayout(1, 4, tiles, build_slots(occupied))
    lexicon = Lexicon(["bats", "bass"])

    result = solve_crossword(layout, "BATS", lexicon)

    assert result.solutions == [{"A1.1": "BATS"}]
    assert "BASS" not in result.candidates["A1.1"]

def test_solver_reports_when_solution_enumeration_is_truncated():
    occupied = {Cell(0, 0), Cell(0, 1)}
    tiles = {
        cell: Tile(cell, cell.col * 100, 0, 90, 90)
        for cell in occupied
    }
    layout = GridLayout(1, 2, tiles, build_slots(occupied))
    lexicon = Lexicon(["ab", "ba"])

    limited = solve_crossword(layout, "AB", lexicon, max_solutions=1)
    exhaustive = solve_crossword(layout, "AB", lexicon, max_solutions=2)

    assert len(limited.solutions) == 1
    assert limited.truncated
    assert len(exhaustive.solutions) == 2
    assert not exhaustive.truncated


def test_recover_drint_on_observed_level_17_grid():
    occupied = {Cell(r, c) for r, c in (
        (0,6), (1,0), (1,1), (1,2), (1,3), (1,4), (1,6),
        (2,0), (2,4), (2,5), (2,6), (3,0), (3,1), (3,2),
        (3,4), (4,2), (4,4), (5,2),
    )}
    fixed = {Cell(1, c): ch for c, ch in enumerate("DRINT")}
    tiles = {
        cell: Tile(cell, cell.col * 100, cell.row * 100, 90, 90,
                   filled=cell in fixed, letter=fixed.get(cell))
        for cell in occupied
    }
    layout = GridLayout(6, 7, tiles, build_slots(occupied))
    lexicon = Lexicon(["PRINT", "TRIP", "RIP", "NIP", "PIT", "TIP", "PIN"])
    assert not solve_crossword(layout, "INPRT", lexicon).solutions
    result, repairs = solve_with_ocr_recovery(layout, "INPRT", lexicon, max_solutions=100)
    assert result.solutions and not result.truncated
    assert repairs == [{"row": 1, "col": 0, "before": "D", "after": "P"}]
    assert layout.tiles[Cell(1, 0)].letter == "P"
    assert layout.tiles[Cell(1, 0)].filled
    assert all(solution["A2.1"] == "PRINT" for solution in result.solutions)


def test_ocr_recovery_refuses_ambiguous_letter_and_preserves_layout():
    tiles = {
        Cell(0, i): Tile(Cell(0, i), i * 100, 0, 90, 90,
                         filled=True, letter=ch)
        for i, ch in enumerate("DIT")
    }
    layout = GridLayout(1, 3, tiles, build_slots(tiles))
    result, repairs = solve_with_ocr_recovery(layout, "HIPST", Lexicon(["HIT", "SIT", "PIT"]))
    assert not result.solutions
    assert repairs == []
    assert layout.tiles[Cell(0, 0)].letter == "D"


def test_ocr_recovery_refuses_capped_search():
    tiles = {
        Cell(0, i): Tile(Cell(0, i), i * 100, 0, 90, 90,
                         filled=True, letter=ch)
        for i, ch in enumerate("DIT")
    }
    layout = GridLayout(1, 3, tiles, build_slots(tiles))
    result, repairs = solve_with_ocr_recovery(layout, "HIPST", Lexicon(["HIT", "SIT", "PIT"]), max_solutions=1)
    assert not result.solutions
    assert not repairs
    assert layout.tiles[Cell(0, 0)].letter == "D"
