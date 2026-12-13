from __future__ import annotations

import json
from pathlib import Path

from wordscaper.models import GridLayout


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
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    puzzles = payload.get("puzzles", [])
    if not isinstance(puzzles, list):
        raise ValueError(f"Invalid Wordscapes answer bank: {file_path}")
    return [item for item in puzzles if isinstance(item, dict)]


def match_answer_bank(
    layout: GridLayout,
    letters: str,
    path: str | Path | None,
) -> dict | None:
    """Match a known puzzle using wheel, grid word lengths and already-filled words.

    Requiring several independently observed filled words prevents a repeated
    letter wheel from selecting the wrong level/version.
    """
    wheel = "".join(sorted(letters.upper()))
    slot_lengths = sorted(slot.length for slot in layout.slots)
    filled_words = completed_slot_words(layout)
    matches = []
    for puzzle in load_answer_bank(path):
        if "".join(sorted(str(puzzle.get("wheel", "")).upper())) != wheel:
            continue
        if sorted(puzzle.get("slot_lengths", [])) != slot_lengths:
            continue
        required = {str(word).upper() for word in puzzle.get("required_filled_words", [])}
        if not required or not required.issubset(filled_words):
            continue
        answers = [str(word).upper() for word in puzzle.get("answers", [])]
        if not answers:
            continue
        matches.append((len(required), puzzle, answers))

    if not matches:
        return None
    matches.sort(key=lambda item: item[0], reverse=True)
    best_score = matches[0][0]
    best = [item for item in matches if item[0] == best_score]
    answer_sets = {tuple(sorted(item[2])) for item in best}
    if len(answer_sets) != 1:
        return None
    _, puzzle, answers = best[0]
    return {
        "id": puzzle.get("id"),
        "level": puzzle.get("level"),
        "pack": puzzle.get("pack"),
        "source": puzzle.get("source"),
        "answers": answers,
        "required_filled_words": sorted(
            str(word).upper() for word in puzzle.get("required_filled_words", [])
        ),
    }
