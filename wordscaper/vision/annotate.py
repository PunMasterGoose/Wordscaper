from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from wordscaper.models import GridLayout
from wordscaper.vision.wheel import WheelLetter


def save_debug_image(
    screenshot: str | Path | np.ndarray,
    output: str | Path,
    layout: GridLayout,
    wheel: list[WheelLetter],
) -> Path:
    """Save a visual audit overlay of detected crossword cells and wheel glyphs."""
    if isinstance(screenshot, (str, Path)):
        image = cv2.imread(str(screenshot))
        if image is None:
            raise FileNotFoundError(f"Could not read screenshot: {screenshot}")
    else:
        image = np.asarray(screenshot).copy()
    if image is None or image.ndim != 3:
        raise ValueError("Expected a color screenshot (H x W x 3).")
    for cell, tile in layout.tiles.items():
        color = (0, 220, 40) if tile.filled else (40, 220, 100)
        cv2.rectangle(
            image,
            (tile.x, tile.y),
            (tile.x + tile.width, tile.y + tile.height),
            color,
            3,
        )
        label = f"{cell.row},{cell.col}"
        if tile.letter:
            label += f"={tile.letter}"
        cv2.putText(
            image,
            label,
            (tile.x + 4, tile.y + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            2,
            cv2.LINE_AA,
        )
    for item in wheel:
        cv2.rectangle(
            image,
            (item.x, item.y),
            (item.x + item.width, item.y + item.height),
            (255, 190, 30),
            3,
        )
        cv2.putText(
            image,
            item.letter,
            (item.x, max(20, item.y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 190, 30),
            2,
            cv2.LINE_AA,
        )
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), image):
        raise OSError(f"Could not write debug image: {output_path}")
    return output_path
