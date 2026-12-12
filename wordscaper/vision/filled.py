from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytesseract

from wordscaper.models import GridLayout
from wordscaper.vision.tesseract import resolve_tesseract_cmd


def read_filled_tile_letters(
    source: str | Path | np.ndarray,
    layout: GridLayout,
    *,
    tesseract_cmd: str | None = None,
    min_confidence: float = 25.0,
) -> GridLayout:
    """OCR white letters on already-filled green crossword cells."""
    if isinstance(source, (str, Path)):
        image = cv2.imread(str(source))
        if image is None:
            raise FileNotFoundError(f"Could not read screenshot: {source}")
    else:
        image = source
    if image is None or image.ndim != 3:
        raise ValueError("Expected a color screenshot (H x W x 3).")

    filled = [(cell, tile) for cell, tile in layout.tiles.items() if tile.filled]
    if not filled:
        return layout

    pytesseract.pytesseract.tesseract_cmd = resolve_tesseract_cmd(
        tesseract_cmd, required=True
    )
    height, width = image.shape[:2]
    for cell, tile in filled:
        px = max(5, round(tile.width * 0.14))
        py = max(5, round(tile.height * 0.14))
        crop = image[
            max(0, tile.y + py):min(height, tile.y + tile.height - py),
            max(0, tile.x + px):min(width, tile.x + tile.width - px),
        ]
        if crop.size == 0:
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

        readings: list[tuple[str, float]] = []
        for threshold in (165, 185, 205, 225):
            binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)[1]
            for psm in (10, 13):
                data = pytesseract.image_to_data(
                    binary,
                    config=(
                        f"--psm {psm} "
                        "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                    ),
                    output_type=pytesseract.Output.DICT,
                )
                for text, confidence in zip(data["text"], data["conf"]):
                    value = text.strip().upper()
                    try:
                        score = float(confidence)
                    except (TypeError, ValueError):
                        continue
                    if len(value) == 1 and value.isalpha() and score >= min_confidence:
                        readings.append((value, score))
        if readings:
            letter, _ = max(readings, key=lambda item: item[1])
            layout.tiles[cell] = replace(tile, letter=letter)

    return layout
