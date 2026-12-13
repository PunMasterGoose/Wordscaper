"""Recognize the home-screen LEVEL button without guessing tap locations."""
from __future__ import annotations

from dataclasses import dataclass
import re

import cv2
import numpy as np
import pytesseract

from wordscaper.vision.tesseract import resolve_tesseract_cmd


@dataclass(frozen=True)
class LevelButton:
    level: int
    bounds: tuple[int, int, int, int]

    @property
    def center(self) -> tuple[int, int]:
        x, y, w, h = self.bounds
        return x + w // 2, y + h // 2


def button_outlines(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Find centered, wide, white-outlined capsules in the lower screen."""
    h, w = image.shape[:2]
    x0, x1 = int(w * .17), int(w * .83)
    y0, y1 = int(h * .61), int(h * .83)
    hsv = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 195), (180, 65, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if not (.38*w <= bw <= .60*w and .035*h <= bh <= .085*h):
            continue
        if not (3.0 <= bw / bh <= 5.5):
            continue
        if abs(x0 + x + bw/2 - w/2) > .05*w:
            continue
        if cv2.contourArea(contour) / (bw*bh) < .82:
            continue
        boxes.append((x+x0, y+y0, bw, bh))
    boxes.sort(key=lambda b: b[2]*b[3], reverse=True)
    unique = []
    for box in boxes:
        if not any(abs(box[0]-b[0]) < .02*w and abs(box[1]-b[1]) < .01*h for b in unique):
            unique.append(box)
    return unique


def detect_level_button(image: np.ndarray, *, tesseract_cmd: str | None = None) -> LevelButton | None:
    """Require both a capsule outline and a complete LEVEL <number> label."""
    boxes = button_outlines(image)
    if not boxes:
        return None
    cmd = resolve_tesseract_cmd(tesseract_cmd, required=False)
    if cmd is None:
        return None
    pytesseract.pytesseract.tesseract_cmd = cmd
    matches = []
    for x, y, w, h in boxes:
        px, py = round(w*.06), round(h*.17)
        crop = image[y+py:y+h-py, x+px:x+w-px]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        binary = cv2.threshold(gray, 205, 255, cv2.THRESH_BINARY_INV)[1]
        label = pytesseract.image_to_string(binary, config="--psm 7 -c tessedit_char_whitelist=LEVEL0123456789").strip().upper()
        match = re.fullmatch(r"LEVEL\s*([1-9]\d{0,5})", label)
        if match:
            matches.append(LevelButton(int(match.group(1)), (x,y,w,h)))
    return matches[0] if len(matches) == 1 else None
