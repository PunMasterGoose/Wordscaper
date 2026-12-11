from __future__ import annotations

from pathlib import Path

from wordscaper.vision.grid import detect_grid
from wordscaper.vision.level import detect_level
from wordscaper.vision.wheel import detect_wheel_letters
from wordscaper.solver.csp import solve_crossword
from wordscaper.solver.lexicon import Lexicon


def analyze_screenshot(
    screenshot: str | Path,
    dictionary: str | Path,
    *,
    max_solutions: int = 25,
    tesseract_cmd: str | None = None,
    debug_image: str | Path | None = None,
) -> dict:
    layout = detect_grid(screenshot)
    wheel = detect_wheel_letters(screenshot, tesseract_cmd=tesseract_cmd)
    letters = "".join(sorted(item.letter for item in wheel))
    if not letters:
        raise ValueError("No wheel letters were recognized. Check the screenshot and OCR setup.")
    lexicon = Lexicon.from_file(dictionary)
    result = solve_crossword(layout, letters, lexicon, max_solutions=max_solutions)
    debug_path = None
    if debug_image is not None:
        from wordscaper.vision.annotate import save_debug_image

        debug_path = str(save_debug_image(screenshot, debug_image, layout, wheel))
    return {
        "level": detect_level(screenshot, tesseract_cmd=tesseract_cmd),
        "letters": letters,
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
