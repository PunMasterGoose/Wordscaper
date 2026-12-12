from __future__ import annotations

from pathlib import Path

from wordscaper.vision.grid import detect_grid
from wordscaper.vision.level import detect_level
from wordscaper.vision.wheel import detect_wheel_letters
from wordscaper.vision.filled import read_filled_tile_letters
from wordscaper.vision.annotate import save_debug_image
from wordscaper.solver.csp import solve_crossword
from wordscaper.solver.lexicon import Lexicon


def analyze_image(
    screenshot: str | Path,
    dictionary: str | Path,
    *,
    max_solutions: int = 25,
    tesseract_cmd: str | None = None,
    debug_image: str | Path | None = None,
    lexicon: Lexicon | None = None,
):
    """Analyze a screenshot and return both the report and reusable geometry."""
    failure_debug_image = None
    if debug_image is not None:
        failure_debug_image = Path(debug_image).with_name("grid_failure.png")
    layout = detect_grid(screenshot, failure_debug_image=failure_debug_image)
    layout = read_filled_tile_letters(
        screenshot, layout, tesseract_cmd=tesseract_cmd
    )
    wheel = detect_wheel_letters(screenshot, tesseract_cmd=tesseract_cmd)
    letters = "".join(sorted(item.letter for item in wheel))
    if not letters:
        raise ValueError("No wheel letters were recognized. Check the screenshot and OCR setup.")
    lexicon = lexicon or Lexicon.from_file(dictionary)
    result = solve_crossword(layout, letters, lexicon, max_solutions=max_solutions)
    debug_path = None
    if debug_image is not None:
        debug_path = str(save_debug_image(screenshot, debug_image, layout, wheel))
    report = {
        "level": detect_level(screenshot, tesseract_cmd=tesseract_cmd),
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
        "contradictions": result.contradictions,
        "dictionary_words": len(lexicon.words),
        "debug_image": debug_path,
    }
    return report, layout, wheel


def analyze_screenshot(
    screenshot: str | Path,
    dictionary: str | Path,
    *,
    max_solutions: int = 25,
    tesseract_cmd: str | None = None,
    debug_image: str | Path | None = None,
) -> dict:
    report, _, _ = analyze_image(
        screenshot,
        dictionary,
        max_solutions=max_solutions,
        tesseract_cmd=tesseract_cmd,
        debug_image=debug_image,
    )
    return report
