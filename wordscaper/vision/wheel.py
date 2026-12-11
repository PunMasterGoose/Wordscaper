from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil

import cv2
import numpy as np
import pytesseract


@dataclass(frozen=True)
class WheelLetter:
    letter: str
    x: int
    y: int
    width: int
    height: int
    confidence: float | None = None

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.width // 2, self.y + self.height // 2)


def _letter_components(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    height, width = image.shape[:2]
    x0, x1 = int(width * 0.16), int(width * 0.84)
    y0, y1 = int(height * 0.55), int(height * 0.88)
    gray = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)

    # The wheel glyphs are bright white. Cropping tightly avoids the hint,
    # shuffle, star and banner controls around the wheel.
    mask = cv2.threshold(gray, 185, 255, cv2.THRESH_BINARY)[1]
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    boxes: list[tuple[int, int, int, int]] = []
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        abs_x, abs_y = int(x + x0), int(y + y0)
        if not (0.014 * width <= w <= 0.20 * width):
            continue
        if not (0.032 * height <= h <= 0.115 * height):
            continue
        if area < 0.00065 * width * height:
            continue
        aspect = w / max(h, 1)
        if not (0.18 <= aspect <= 1.8):
            continue
        boxes.append((abs_x, abs_y, int(w), int(h)))
    return boxes


def detect_wheel_letters(
    source: str | Path | np.ndarray,
    *,
    tesseract_cmd: str | None = None,
) -> list[WheelLetter]:
    """Segment and OCR each individual letter in the lower letter wheel.

    Requires the Tesseract OCR executable in PATH. Each glyph is OCR'd
    separately so repeated letters (e.g. the two Ls in ALLW) remain distinct.
    """
    if isinstance(source, (str, Path)):
        image = cv2.imread(str(source))
        if image is None:
            raise FileNotFoundError(f"Could not read screenshot: {source}")
    else:
        image = source
    if image is None or image.ndim != 3:
        raise ValueError("Expected a color screenshot (H x W x 3).")

    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    if not shutil.which(pytesseract.pytesseract.tesseract_cmd) and not Path(
        pytesseract.pytesseract.tesseract_cmd
    ).exists():
        raise RuntimeError(
            "Tesseract OCR was not found. Install Tesseract and add its executable to PATH, "
            "or pass --tesseract-cmd with the full path."
        )

    height, width = image.shape[:2]
    boxes = _letter_components(image)
    letters: list[WheelLetter] = []
    for x, y, w, h in boxes:
        pad = max(8, int(round(width * 0.018)))
        crop = image[
            max(0, y - pad) : min(height, y + h + pad),
            max(0, x - pad) : min(width, x + w + pad),
        ]
        config = "--psm 10 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        data = pytesseract.image_to_data(
            crop, config=config, output_type=pytesseract.Output.DICT
        )
        found = [
            (text.strip().upper(), float(conf))
            for text, conf in zip(data["text"], data["conf"])
            if text.strip() and text.strip().isalpha() and len(text.strip()) == 1
        ]
        if not found:
            continue
        letter, confidence = max(found, key=lambda item: item[1])
        if letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            letters.append(WheelLetter(letter, x, y, w, h, confidence))

    # Stable visual order: top-to-bottom, then left-to-right. Duplicates remain.
    letters.sort(key=lambda item: (item.center[1], item.center[0]))
    return letters
