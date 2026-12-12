from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytesseract

from wordscaper.models import GridLayout, Tile
from wordscaper.vision.tesseract import resolve_tesseract_cmd


def _is_narrow_i(
    gray: np.ndarray,
    tile_width: int,
    tile_height: int,
    *,
    white_glyph: bool,
) -> bool:
    """Recognize the thin vertical Wordscapes I independently of Tesseract."""
    threshold = 205 if white_glyph else 110
    polarity = cv2.THRESH_BINARY if white_glyph else cv2.THRESH_BINARY_INV
    mask = cv2.threshold(gray, threshold, 255, polarity)[1]
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if area < max(80, tile_width * tile_height * 0.035):
            continue
        if height < tile_height * 0.40:
            continue
        if width > tile_width * 0.22:
            continue
        if width / max(height, 1) > 0.28:
            continue
        center_x = x + width / 2
        if abs(center_x - gray.shape[1] / 2) > gray.shape[1] * 0.22:
            continue
        return True
    return False


def _read_cell_letter(
    crop: np.ndarray,
    tile: Tile,
    *,
    min_confidence: float,
) -> str | None:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if _is_narrow_i(
        gray, tile.width, tile.height, white_glyph=tile.filled
    ):
        return "I"

    gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    if tile.filled:
        thresholds = (150, 165, 180, 195, 210, 225, 240)
        polarity = cv2.THRESH_BINARY
    else:
        thresholds = (50, 65, 80, 95, 110, 125, 140)
        polarity = cv2.THRESH_BINARY_INV

    readings: list[tuple[str, float]] = []
    for threshold in thresholds:
        binary = cv2.threshold(gray, threshold, 255, polarity)[1]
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
    if not readings:
        return None
    return max(readings, key=lambda item: item[1])[0]


def read_filled_tile_letters(
    source: str | Path | np.ndarray,
    layout: GridLayout,
    *,
    tesseract_cmd: str | None = None,
    min_confidence: float = 45.0,
) -> GridLayout:
    """Read letters on green completed cells and revealed letters on pale cells."""
    if isinstance(source, (str, Path)):
        image = cv2.imread(str(source))
        if image is None:
            raise FileNotFoundError(f"Could not read screenshot: {source}")
    else:
        image = source
    if image is None or image.ndim != 3:
        raise ValueError("Expected a color screenshot (H x W x 3).")

    if not layout.tiles:
        return layout

    pytesseract.pytesseract.tesseract_cmd = resolve_tesseract_cmd(
        tesseract_cmd, required=True
    )
    height, width = image.shape[:2]
    for cell, tile in list(layout.tiles.items()):
        px = max(4, round(tile.width * 0.12))
        py = max(4, round(tile.height * 0.12))
        crop = image[
            max(0, tile.y + py):min(height, tile.y + tile.height - py),
            max(0, tile.x + px):min(width, tile.x + tile.width - px),
        ]
        if crop.size == 0:
            continue
        letter = _read_cell_letter(
            crop, tile, min_confidence=min_confidence
        )
        if letter:
            layout.tiles[cell] = replace(tile, letter=letter)

    return layout
