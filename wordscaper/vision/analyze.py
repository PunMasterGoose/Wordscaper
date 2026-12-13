from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from wordscaper.vision.grid import detect_grid
from wordscaper.vision.level import detect_level
from wordscaper.vision.wheel import detect_wheel_letters
from wordscaper.vision.filled import read_filled_tile_letters
from wordscaper.vision.annotate import save_debug_image
from wordscaper.solver.csp import solve_crossword
from wordscaper.solver.lexicon import Lexicon
from wordscaper.solver.answer_bank import match_answer_bank


def analyze_image(
    screenshot: str | Path | np.ndarray,
    dictionary: str | Path,
    *,
    max_solutions: int = 25,
    tesseract_cmd: str | None = None,
    debug_image: str | Path | None = None,
    lexicon: Lexicon | None = None,
    answer_bank_path: str | Path | None = "data/wordscapes_answers.json",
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
    answer_bank_match = match_answer_bank(layout, letters, answer_bank_path)
    solver_lexicon = (
        Lexicon(answer_bank_match["answers"])
        if answer_bank_match is not None
        else lexicon
    )
    started = time.perf_counter()
    result = solve_crossword(layout, letters, solver_lexicon, max_solutions=max_solutions)
    timings["solver"] = time.perf_counter() - started

    started = time.perf_counter()
    level = detect_level(image, tesseract_cmd=tesseract_cmd)
    timings["level"] = time.perf_counter() - started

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
        "answer_bank_match": (
            {key: value for key, value in answer_bank_match.items() if key != "answers"}
            if answer_bank_match is not None else None
        ),
        "solutions_exhaustive": not result.truncated,
        "contradictions": result.contradictions,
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
