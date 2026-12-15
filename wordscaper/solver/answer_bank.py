from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from functools import lru_cache

from wordscaper.models import GridLayout
from wordscaper.solver.csp import solve_crossword
from wordscaper.solver.lexicon import Lexicon


def completed_slot_words(layout: GridLayout) -> set[str]:
    """Return words whose every tile is already green and has a recognized letter."""
    completed = set()
    for slot in layout.slots:
        tiles = [layout.tiles[cell] for cell in slot.cells]
        if tiles and all(tile.filled and tile.letter for tile in tiles):
            completed.add("".join(tile.letter for tile in tiles).upper())
    return completed


def load_answer_bank(path: str | Path | None) -> list[dict]:
    if path is None:
        return []
    file_path = Path(path)
    if not file_path.exists():
        return []
    stat = file_path.stat()
    return list(_read_bank(file_path.resolve(), stat.st_mtime_ns, stat.st_size))


@lru_cache(maxsize=4)
def _read_bank(file_path, modified, size):
    """Cache the parsed catalog until a pull changes its timestamp or size."""
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    puzzles = payload.get("puzzles", [])
    if not isinstance(puzzles, list):
        raise ValueError(f"Invalid Wordscapes answer bank: {file_path}")
    entries = [item for item in puzzles if isinstance(item, dict)]
    for level, pack, wheel, count, words in payload.get("catalog", []):
        answers = words.split()
        entries.append({
            "id": f"catalog-{level}-{wheel.lower()}",
            "level": level, "pack": pack, "wheel": wheel,
            "tile_count": count, "answers": answers,
            "slot_lengths": sorted(map(len, answers)),
            "source": f"https://wordscapesanswer.com/level-{level}/",
            "catalog": True,
        })
    return tuple(entries)


def near_catalog_entry(entries, letters, layout, level=None):
    """Identify a unique catalog board without demanding perfect grid OCR.

    When a level number is unavailable, the wheel must identify one catalog
    entry globally, and the visible tile/slot counts must independently agree.
    This is a hint for verified recovery, never proof of a completed word.
    """
    wheel = "".join(sorted(letters.upper()))
    matches = [entry for entry in entries
               if entry.get("catalog") and entry.get("wheel") == wheel
               and (level is None or entry.get("level") == level)]
    if len(matches) != 1:
        return None
    entry = matches[0]
    if (abs(layout.occupied_count - entry["tile_count"]) > 2
            or abs(len(layout.slots) - len(entry["answers"])) > 1):
        return None
    if level is None:
        if not completed_slot_words(layout) <= set(entry["answers"]):
            return None
        observed = Counter(slot.length for slot in layout.slots)
        expected = Counter(map(len, entry["answers"]))
        if sum((observed-expected).values()) + sum((expected-observed).values()) > 4:
            return None
    return entry


def _match_payload(puzzle: dict, answers: list[str], remaining: list[str]) -> dict:
    return {
        "id": puzzle.get("id"),
        "level": puzzle.get("level"),
        "pack": puzzle.get("pack"),
        "source": puzzle.get("source"),
        "catalog": puzzle.get("catalog", False),
        "wheel": str(puzzle.get("wheel", "")).upper(),
        "answers": [str(word).upper() for word in answers],
        "remaining_answers": [str(word).upper() for word in remaining],
        "required_filled_words": sorted(
            str(word).upper() for word in puzzle.get("required_filled_words", [])
        ),
    }


def match_answer_bank(
    layout: GridLayout,
    letters: str,
    path: str | Path | None,
) -> dict | None:
    """Match a known puzzle by its full signature or an explicit progression signature.

    Full-board matches require wheel, all slot lengths, and several completed
    words. A progression signature is an exact, pre-recorded partial board
    shape and letter pattern, allowing recovery after the game removes solved
    words from the visible crossword.
    """
    wheel = "".join(sorted(letters.upper()))
    slot_lengths = sorted(slot.length for slot in layout.slots)
    filled_words = completed_slot_words(layout)
    observed_patterns = {
        slot.slot_id: "".join(layout.tiles[cell].letter or "_" for cell in slot.cells)
        for slot in layout.slots
    }
    matches = []
    alternatives = []

    for puzzle in load_answer_bank(path):
        puzzle_wheel = "".join(sorted(str(puzzle.get("wheel", "")).upper()))
        if puzzle_wheel != wheel:
            continue

        answers = [str(word).upper() for word in puzzle.get("answers", [])]
        if not answers:
            continue

        if puzzle.get("catalog"):
            # Numbers can be misread and level orders vary across versions.
            # Require a complete assignment using every listed answer once.
            if (puzzle["slot_lengths"] != slot_lengths
                    or puzzle["tile_count"] != layout.occupied_count
                    or not filled_words <= set(answers)):
                continue
            trial = solve_crossword(layout, wheel, Lexicon(answers), max_solutions=1)
            if trial.solutions and Counter(trial.solutions[0].values()) == Counter(answers):
                alternatives.append((0, puzzle, answers, answers))
            continue

        if sorted(puzzle.get("slot_lengths", [])) == slot_lengths:
            required = {str(word).upper() for word in puzzle.get("required_filled_words", [])}
            expected_cells = puzzle.get("occupied_cells")
            if expected_cells is not None and {
                tuple(cell) for cell in expected_cells
            } != {(cell.row, cell.col) for cell in layout.tiles}:
                # A shifted scan can preserve the crossword despite different
                # coordinates. Prove every crossing against the live slots.
                if (len(expected_cells) == layout.occupied_count
                        and len(answers) == len(layout.slots)
                        and len(filled_words) >= 2
                        and required <= filled_words <= set(answers)):
                    trial = solve_crossword(layout, wheel, Lexicon(answers), max_solutions=2)
                    if (not trial.truncated and len(trial.solutions) == 1
                            and Counter(trial.solutions[0].values()) == Counter(answers)):
                        alternatives.append((0, puzzle, answers, answers))
                continue
            exact_start = (puzzle.get("match_empty_layout") and expected_cells
                           and filled_words <= set(answers))
            if (required and required.issubset(filled_words)) or exact_start:
                matches.append((len(required), puzzle, answers, answers))
                continue

        for signature in puzzle.get("progress_signatures", []):
            expected_patterns = {
                str(slot_id): str(pattern).upper()
                for slot_id, pattern in signature.get("slot_patterns", {}).items()
            }
            if not expected_patterns or observed_patterns != expected_patterns:
                continue
            expected_count = signature.get("tile_count")
            if expected_count is not None and layout.occupied_count != int(expected_count):
                continue
            remaining = [
                str(word).upper()
                for word in signature.get("remaining_answers", [])
            ]
            if not remaining or not set(remaining).issubset(answers):
                continue
            # Prefer exact partial signatures with more observed fixed letters.
            fixed_count = sum(len(pattern) - pattern.count("_") for pattern in expected_patterns.values())
            matches.append((100 + fixed_count, puzzle, answers, remaining))

    if not matches:
        matches = alternatives
    if not matches:
        return None
    matches.sort(key=lambda item: item[0], reverse=True)
    best_score = matches[0][0]
    best = [item for item in matches if item[0] == best_score]
    answer_sets = {
        (tuple(sorted(item[2])), tuple(sorted(item[3])))
        for item in best
    }
    if len(answer_sets) != 1:
        return None
    _, puzzle, answers, remaining = best[0]
    return _match_payload(puzzle, answers, remaining)

