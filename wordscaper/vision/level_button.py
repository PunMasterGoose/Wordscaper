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


def _decorated_button(image, tesseract_cmd=None):
    """Home logo and numbered text provide independent evidence if the
    capsule is interrupted by a butterfly or another decorative overlay."""
    h,w = image.shape[:2]
    logo = image[round(.15*h):round(.23*h),round(.04*w):round(.96*w)]
    mask = (logo.min(axis=2)>205).astype(np.uint8)*255
    _,_,stats,_ = cv2.connectedComponentsWithStats(mask)
    if sum(.028*h <= bh <= .065*h and area >= .0005*w*h
           for x,y,bw,bh,area in stats[1:]) < 5:
        return None
    cmd = resolve_tesseract_cmd(tesseract_cmd,required=False)
    if not cmd:
        return None
    pytesseract.pytesseract.tesseract_cmd = cmd
    text = pytesseract.image_to_string(
        255-mask,config="--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    )
    # The O in the Wordscapes logo is a colored sun, absent in a white mask.
    if "".join(text.upper().split()) not in {"WORDSCAPES","WRDSCAPES","W0RDSCAPES"}:
        return None
    x0,x1 = round(.25*w),round(.75*w)
    y0,y1 = round(.63*h),round(.80*h)
    crop = image[y0:y1,x0:x1]
    mask = (crop.min(axis=2)>205).astype(np.uint8)*255
    _,_,stats,_ = cv2.connectedComponentsWithStats(mask)
    glyphs = [(x,y,bw,bh) for x,y,bw,bh,area in stats[1:]
              if .013*h <= bh <= .035*h and .006*w <= bw <= .09*w
              and area >= .00005*w*h]
    groups = []
    for box in sorted(glyphs,key=lambda b:b[1]+b[3]/2):
        cy = box[1]+box[3]/2
        if groups and abs(cy-np.median([b[1]+b[3]/2 for b in groups[-1]])) <= .008*h:
            groups[-1].append(box)
        else:
            groups.append([box])
    matches = []
    for group in groups:
        if not 6 <= len(group) <= 12:
            continue
        l = min(b[0] for b in group)
        r = max(b[0]+b[2] for b in group)
        t = min(b[1] for b in group)
        b = max(v[1]+v[3] for v in group)
        if not .19*w <= r-l <= .42*w or abs((l+r)/2+x0-w/2) > .055*w:
            continue
        line = np.full((b-t+16,r-l+16),255,np.uint8)
        line[8:-8,8:-8] = 255-mask[t:b,l:r]
        label = pytesseract.image_to_string(
            line,config="--psm 7 -c tessedit_char_whitelist=LEVEL0123456789"
        ).strip().upper()
        match = re.fullmatch(r"LEVEL\s*([1-9]\d{0,5})",label)
        if match:
            matches.append(LevelButton(int(match.group(1)),
                                       (int(x0+l),int(y0+t),int(r-l),int(b-t))))
    return matches[0] if len(matches)==1 else None


def detect_level_button(image: np.ndarray, *, tesseract_cmd: str | None = None) -> LevelButton | None:
    """Require both a capsule outline and a complete LEVEL <number> label."""
    boxes = button_outlines(image)
    if not boxes:
        return _decorated_button(image,tesseract_cmd)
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
    if len(matches) == 1:
        return matches[0]
    return _decorated_button(image,tesseract_cmd) if not matches else None
