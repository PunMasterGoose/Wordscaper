from __future__ import annotations

import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from wordscaper.models import Cell, build_slots
from wordscaper.vision.grid import detect_grid
from wordscaper.vision.level import detect_level
from wordscaper.vision.wheel import detect_wheel_letters
from wordscaper.vision.filled import read_filled_tile_letters
from wordscaper.vision.annotate import save_debug_image
from wordscaper.solver.csp import solve_with_ocr_recovery
from wordscaper.solver.lexicon import Lexicon
from wordscaper.solver.answer_bank import load_answer_bank, match_answer_bank


def _recover_extra_tile(layout, letters, level, bank_path, active, max_solutions):
    """Try one blank spur only when an exact known board proves the repair."""
    if not any(slot.length == 2 for slot in layout.slots):
        return None
    repairs = []
    for puzzle in load_answer_bank(bank_path):
        if "".join(sorted(puzzle.get("wheel", "").upper())) != letters:
            continue
        if level is not None and level != puzzle.get("level"):
            continue
        if level is None and (not active or active.get("id") != puzzle.get("id")):
            continue
        expected = {Cell(*rc) for rc in puzzle.get("occupied_cells", [])}
        observed = set(layout.tiles)
        if not expected or not expected < observed or len(observed - expected) != 1:
            continue
        extra, = observed - expected
        tile = layout.tiles[extra]
        if tile.filled or tile.letter:
            continue
        if [s.length for s in layout.slots if extra in s.cells] != [2]:
            continue
        trial = replace(layout, tiles={c: t for c, t in layout.tiles.items() if c != extra},
                        slots=build_slots(expected))
        result, corrections = solve_with_ocr_recovery(
            trial, letters, Lexicon(puzzle["answers"]), max_solutions=max_solutions
        )
        if not result.solutions or result.truncated:
            continue
        match = match_answer_bank(trial, letters, bank_path)
        if match and match["id"] == puzzle.get("id"):
            repairs.append((trial, match, result, corrections, extra))
    return repairs[0] if len(repairs) == 1 else None


def analyze_image(
    screenshot: str | Path | np.ndarray,
    dictionary: str | Path,
    *,
    max_solutions: int = 25,
    tesseract_cmd: str | None = None,
    debug_image: str | Path | None = None,
    lexicon: Lexicon | None = None,
    answer_bank_path: str | Path | None = "data/wordscapes_answers.json",
    answer_bank_override: dict | None = None,
    excluded_answers: set[str] | None = None,
):
    """Analyze one in-memory BGR frame and return the report and reusable geometry."""
    total_started = time.perf_counter()
    if isinstance(screenshot, (str, Path)):
        image = cv2.imread(str(screenshot))
        if image is None:
            raise FileNotFoundError(f"Could not read screenshot: {screenshot}")
    else:
        image = np.asarray(screenshot)
    if image is None or image.ndim != 3:
        raise ValueError("Expected a color screenshot (H x W x 3).")

    timings: dict[str, float] = {}

    started = time.perf_counter()
    failure_debug_image = None
    if debug_image is not None:
        failure_debug_image = Path(debug_image).with_name("grid_failure.png")
    layout = detect_grid(image, failure_debug_image=failure_debug_image)
    timings["grid"] = time.perf_counter() - started

    started = time.perf_counter()
    layout = read_filled_tile_letters(
        image, layout, tesseract_cmd=tesseract_cmd
    )
    timings["fixed_letters"] = time.perf_counter() - started

    started = time.perf_counter()
    wheel = detect_wheel_letters(image, tesseract_cmd=tesseract_cmd)
    letters = "".join(sorted(item.letter for item in wheel))
    if not letters:
        raise ValueError("No wheel letters were recognized. Check the screenshot and OCR setup.")
    timings["wheel"] = time.perf_counter() - started

    lexicon = lexicon or Lexicon.from_file(dictionary)

    started = time.perf_counter()
    level = detect_level(image, tesseract_cmd=tesseract_cmd)
    timings["level"] = time.perf_counter() - started

    answer_bank_match = None
    if answer_bank_override is not None:
        override_wheel = "".join(sorted(str(answer_bank_override.get("wheel", "")).upper()))
        current_wheel = "".join(sorted(letters.upper()))
        answer_lengths = Counter(
            len(str(word)) for word in answer_bank_override.get("answers", [])
        )
        current_lengths = Counter(slot.length for slot in layout.slots)
        level_compatible = (
            level is None
            or answer_bank_override.get("level") is None
            or level == answer_bank_override.get("level")
        )
        shape_compatible = all(
            count <= answer_lengths[length]
            for length, count in current_lengths.items()
        )
        if (
            override_wheel == current_wheel
            and level_compatible
            and shape_compatible
        ):
            answer_bank_match = dict(answer_bank_override)
    if answer_bank_match is None:
        answer_bank_match = match_answer_bank(layout, letters, answer_bank_path)

    started = time.perf_counter()
    if answer_bank_match is not None:
        bank_words = answer_bank_match.get(
            "remaining_answers", answer_bank_match["answers"]
        )
        excluded = {str(word).upper() for word in (excluded_answers or set())}
        # Completed words still constrain slots when the full board is visible.
        # Only a genuinely reduced board can exclude already-entered answers.
        full_board = len(layout.slots) == len(answer_bank_match["answers"])
        solver_words = [
            str(word).upper() for word in bank_words
            if full_board or str(word).upper() not in excluded
        ]
        solver_lexicon = Lexicon(solver_words)
    else:
        solver_lexicon = lexicon
    result, ocr_corrections = solve_with_ocr_recovery(
        layout, letters, solver_lexicon, max_solutions=max_solutions
    )
    # A completed word can be misread before the initial bank lookup.
    # Recheck the signature after conservative dictionary OCR recovery.
    if answer_bank_match is None and ocr_corrections:
        repaired_match = match_answer_bank(layout, letters, answer_bank_path)
        if repaired_match is not None:
            bank_result, _ = solve_with_ocr_recovery(
                layout, letters, Lexicon(repaired_match["remaining_answers"]),
                max_solutions=max_solutions,
            )
            if bank_result.solutions:
                answer_bank_match = repaired_match
                result = bank_result
    removed_tile = None
    if not result.solutions:
        repair = _recover_extra_tile(
            layout, letters, level, answer_bank_path, answer_bank_override, max_solutions
        )
        if repair is not None:
            layout, answer_bank_match, result, ocr_corrections, extra = repair
            removed_tile = [extra.row, extra.col]
    timings["solver"] = time.perf_counter() - started

    debug_path = None
    if debug_image is not None:
        started = time.perf_counter()
        debug_path = str(save_debug_image(image, debug_image, layout, wheel))
        timings["debug_image"] = time.perf_counter() - started

    timings["total"] = time.perf_counter() - total_started
    report = {
        "level": level,
        "letters": letters,
        "filled_cells": {
            f"{cell.row},{cell.col}": tile.letter
            for cell, tile in layout.tiles.items()
            if tile.filled
        },
        "wheel": [
            {"letter": item.letter, "center": list(item.center), "confidence": item.confidence}
            for item in wheel
        ],
        "grid": layout.to_dict(),
        "candidates": result.candidates,
        "solutions": result.solutions,
        "answer_bank_match": answer_bank_match,
        "solutions_exhaustive": not result.truncated,
        "contradictions": result.contradictions,
        "removed_extra_tile": removed_tile,
        "ocr_corrections": ocr_corrections,
        "dictionary_words": len(lexicon.words),
        "debug_image": debug_path,
        "timings": {key: round(value, 3) for key, value in timings.items()},
    }
    return report, layout, wheel


def analyze_screenshot(
    screenshot: str | Path,
    dictionary: str | Path,
    *,
    max_solutions: int = 25,
    tesseract_cmd: str | None = None,
    debug_image: str | Path | None = None,
    answer_bank_path: str | Path | None = "data/wordscapes_answers.json",
) -> dict:
    report, _, _ = analyze_image(
        screenshot,
        dictionary,
        max_solutions=max_solutions,
        tesseract_cmd=tesseract_cmd,
        debug_image=debug_image,
        answer_bank_path=answer_bank_path,
    )
    return report
