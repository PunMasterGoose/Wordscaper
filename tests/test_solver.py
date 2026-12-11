from wordscaper.models import Cell, GridLayout, Tile, build_slots
from wordscaper.solver.csp import solve_crossword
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
