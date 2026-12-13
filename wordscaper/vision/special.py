"""Recognize the Word Drop special puzzle without crossword geometry."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np
import pytesseract

from wordscaper.vision.tesseract import resolve_tesseract_cmd


def _read(frame, bounds, cmd, *, digits=False):
    w, h = frame.size
    x, y, x2, y2 = bounds
    crop = np.asarray(frame.crop((round(x*w), round(y*h), round(x2*w), round(y2*h))).convert("RGB"))
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    mask = cv2.inRange(gray, 205, 255)
    if not .012 < np.mean(mask != 0) < .65:
        return ""
    mask = cv2.resize(255-mask, None, fx=3 if digits else 2, fy=3 if digits else 2)
    pytesseract.pytesseract.tesseract_cmd = cmd
    config = "--psm 10 -c tessedit_char_whitelist=0123456789" if digits else '--psm 7 -c tessedit_char_whitelist="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 "'
    return "".join(pytesseract.image_to_string(mask, config=config).upper().split())


def word_drop_count(frame, tesseract_cmd=None):
    """Require the WORDS LEFT heading; do not interpret unrelated numbers."""
    cmd = resolve_tesseract_cmd(tesseract_cmd, required=False)
    if not cmd or frame.width >= frame.height:
        return None
    text = _read(frame, (.31,.136,.69,.156), cmd)
    match = re.fullmatch(r"([0-9SOIL]{1,2})WORDS?LEFT", text)
    if not match:
        return None
    number = match.group(1).translate(str.maketrans("SOIL", "5011"))
    return int(number) if number.isdigit() and int(number) <= 30 else None


def word_drop_entry(frame, tesseract_cmd=None):
    """Two independent button labels guard the tap on the home screen."""
    cmd = resolve_tesseract_cmd(tesseract_cmd, required=False)
    if not cmd or frame.width >= frame.height:
        return None
    if _read(frame, (.27,.71,.73,.76), cmd) != "SPECIALPUZZLE":
        return None
    if _read(frame, (.32,.76,.69,.79), cmd) != "WORDDROP":
        return None
    return (round(frame.width*.50), round(frame.height*.735))


def valid_drop_wheel(wheel, frame):
    """Require a complete, evenly distributed ring before sending input."""
    if not 4 <= len(wheel) <= 8:
        return False
    centers = np.array([g.center for g in wheel], dtype=float)
    midpoint = np.mean(centers, axis=0)
    if abs(midpoint[0]/frame.width-.5) > .045 or abs(midpoint[1]/frame.height-.72) > .055:
        return False
    offsets = centers - midpoint
    radii = np.linalg.norm(offsets, axis=1)
    if radii.min() < frame.width*.16 or radii.max() > frame.width*.32:
        return False
    if radii.max()/radii.min() > 1.45:
        return False
    angles = np.sort(np.arctan2(offsets[:,1], offsets[:,0]))
    gaps = np.diff(np.r_[angles, angles[0]+2*np.pi])
    expected = 2*np.pi/len(wheel)
    return bool(gaps.min() > expected*.55 and gaps.max() < expected*1.45)


def drop_candidates(lexicon, letters, frequencies, attempted):
    """Prefer common catalog words, then other legal dictionary words."""
    words = {w for length in range(3, len(letters)+1)
             for w in lexicon.candidates(letters, length)}
    return sorted(words-attempted, key=lambda w: (
        -int(frequencies.get(w, 0)>0), -len(w), -frequencies.get(w,0), w
    ))


@dataclass
class DropSession:
    letters: str = ""
    count: int | None = None
    attempted: set[str] = field(default_factory=set)

    def observe(self, letters, count):
        if letters != self.letters or (self.count is not None and count > self.count):
            self.attempted.clear()
        self.letters, self.count = letters, count

    def reset(self):
        self.letters = ""
        self.count = None
        self.attempted.clear()
