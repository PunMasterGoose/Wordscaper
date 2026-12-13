from __future__ import annotations

from pathlib import Path
import re

import cv2
import numpy as np
import pytesseract

from wordscaper.vision.tesseract import resolve_tesseract_cmd


def detect_level(source: str | Path | np.ndarray, *, tesseract_cmd: str | None = None) -> int | None:
    """Read the level number from the top-center heading, when visible."""
    if isinstance(source, (str, Path)):
        image = cv2.imread(str(source))
        if image is None:
            raise FileNotFoundError(f"Could not read screenshot: {source}")
    else:
        image = np.asarray(source)
    if image is None or image.ndim != 3:
        raise ValueError("Expected a color screenshot (H x W x 3).")
    resolved_tesseract = resolve_tesseract_cmd(tesseract_cmd, required=False)
    if resolved_tesseract is None:
        return None
    pytesseract.pytesseract.tesseract_cmd = resolved_tesseract
    height, width = image.shape[:2]
    crop = image[int(height * 0.055) : int(height * 0.13), int(width * 0.32) : int(width * 0.68)]
    text = pytesseract.image_to_string(
        crop, config="--psm 6 -c tessedit_char_whitelist=LEVEL0123456789"
    ).upper()
    match = re.search(r"LEVEL\s*(\d+)", text)
    return int(match.group(1)) if match else None
