"""Recognize the Word Drop special puzzle without crossword geometry."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np
import pytesseract

from wordscaper.vision.tesseract import resolve_tesseract_cmd
from wordscaper.vision.wheel import WheelLetter


def _read(frame, bounds, cmd, *, digits=False, white_only=False):
    w, h = frame.size
    x, y, x2, y2 = bounds
    crop = np.asarray(frame.crop((round(x*w), round(y*h), round(x2*w), round(y2*h))).convert("RGB"))
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    mask = cv2.inRange(crop.min(axis=2) if white_only else gray, 205, 255)
    if not .012 < np.mean(mask != 0) < .65:
        return ""
    mask = 255-mask
    if white_only:
        mask = cv2.copyMakeBorder(mask,8,8,8,8,cv2.BORDER_CONSTANT,value=255)
    mask = cv2.resize(mask, None, fx=3 if digits else 2, fy=3 if digits else 2)
    pytesseract.pytesseract.tesseract_cmd = cmd
    # pytesseract splits config using shlex (non-POSIX on Windows).
    # Keep every argument free of embedded quotes or whitespace.
    # Spaces need not be whitelisted: _read normalizes them away anyway.
    config = ("--psm 10 -c tessedit_char_whitelist=0123456789" if digits
              else "--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")
    return "".join(pytesseract.image_to_string(mask, config=config).upper().split())


# The home button moves with banner/layout changes. Keep both label crops
# together so OCR cannot accidentally pair words from unrelated controls.
_ENTRY_LAYOUTS = (
    ((.27,.71,.73,.76),(.32,.76,.69,.79),.735),
    ((.29,.685,.71,.717),(.32,.73,.69,.76),.701),
)


def _entry_green_score(frame, bounds):
    w,h = frame.size
    x,y,x2,y2 = bounds
    patch = np.asarray(frame.crop((round(x*w),round(y*h),round(x2*w),round(y2*h))).convert("RGB"))
    hsv = cv2.cvtColor(patch,cv2.COLOR_RGB2HSV)
    return float(np.mean(cv2.inRange(hsv,(50,140,135),(95,255,255)) != 0))


def entry_button_boxes(frame):
    """Locate the green two-tier entrance, independent of theme or height."""
    w,h = frame.size
    if w >= h:
        return []
    x0,x1 = round(.20*w),round(.80*w)
    y0,y1 = round(.63*h),round(.84*h)
    crop = np.asarray(frame.crop((x0,y0,x1,y1)).convert("RGB"))
    hsv = cv2.cvtColor(crop,cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv,(58,150,150),(95,255,255))
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x,y,bw,bh = cv2.boundingRect(contour)
        if (.40*w <= bw <= .56*w and .065*h <= bh <= .115*h
                and 2.0 <= bw/bh <= 3.5
                and abs(x0+x+bw/2-w/2) <= .035*w
                and .22 <= cv2.contourArea(contour)/(bw*bh) <= .95):
            boxes.append((x0+x,y0+y,bw,bh))
    return sorted(boxes,key=lambda b:b[2]*b[3],reverse=True)


def _button_layout(frame, box):
    x,y,bw,bh = box
    w,h = frame.size
    def bounds(a,b,c,d):
        return ((x+a*bw)/w,(y+b*bh)/h,(x+c*bw)/w,(y+d*bh)/h)
    return (bounds(.055,.12,.945,.48),bounds(.17,.65,.83,.92),
            (y+.32*bh)/h)


def special_screen_hints(frame):
    """Cheap color cues for the wooden header and green entrance capsule.
    
    They are dispatch hints only; text OCR still verifies every action.
    """
    def fraction(bounds, lower, upper):
        w, h = frame.size
        x,y,x2,y2 = bounds
        patch = np.asarray(frame.crop((round(x*w),round(y*h),round(x2*w),round(y2*h))).convert("RGB"))
        hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
        return np.mean(cv2.inRange(hsv, lower, upper) != 0)
    wooden = any(fraction(bounds,(5,75,95),(35,255,255)) > .40
                 for bounds in ((.15,.137,.85,.158),(.15,.14,.85,.165)))
    green = any(_entry_green_score(frame, lower) > .35
                for _,lower,_ in _ENTRY_LAYOUTS) or bool(entry_button_boxes(frame))
    return bool(wooden), bool(green)


def word_drop_count(frame, tesseract_cmd=None):
    """Require the WORDS LEFT heading; do not interpret unrelated numbers."""
    cmd = resolve_tesseract_cmd(tesseract_cmd, required=False)
    if not cmd or frame.width >= frame.height:
        return None
    for bounds in ((.31,.136,.69,.156),(.30,.14,.70,.165),(.31,.144,.69,.163)):
        text = _read(frame,bounds,cmd)
        match = re.fullmatch(r"([0-9SOIL]{1,2})WORDS?LEFT",text)
        if match:
            number = match.group(1).translate(str.maketrans("SOIL","5011"))
            if number.isdigit() and int(number) <= 30:
                return int(number)
    return None


def word_drop_entry(frame, tesseract_cmd=None):
    """Two independent button labels guard the tap on the home screen."""
    cmd = resolve_tesseract_cmd(tesseract_cmd, required=False)
    if not cmd or frame.width >= frame.height:
        return None
    # Prefer the live contour: tight text crops avoid animated sparkles
    # and background detail. Retain historical layouts as a fallback.
    layouts = [_button_layout(frame,box) for box in entry_button_boxes(frame)]
    layouts += sorted(_ENTRY_LAYOUTS,
                      key=lambda item: _entry_green_score(frame,item[1]),reverse=True)
    for upper,lower,center_y in layouts:
        if _read(frame,upper,cmd,white_only=True) != "SPECIALPUZZLE":
            continue
        if _read(frame,lower,cmd,white_only=True) != "WORDDROP":
            continue
        return (round(frame.width*.50),round(frame.height*center_y))
    return None


def valid_drop_wheel(wheel, frame):
    """Require a complete, evenly distributed ring before sending input."""
    if not 4 <= len(wheel) <= 8:
        return False
    return _valid_drop_centers([g.center for g in wheel],frame)


def drop_wheel_matches(wheel, frame, expected_letters):
    """Validate a fresh wheel capture against the letters used to choose a word."""
    return (
        valid_drop_wheel(wheel, frame)
        and "".join(sorted(g.letter for g in wheel)) == expected_letters
    )


def _valid_drop_centers(points,frame):
    if not 4 <= len(points) <= 8:
        return False
    centers = np.array(points,dtype=float)
    midpoint = np.mean(centers, axis=0)
    if abs(midpoint[0]/frame.width-.5) > .045 or not .665 <= midpoint[1]/frame.height <= .835:
        return False
    offsets = centers - midpoint
    radii = np.linalg.norm(offsets, axis=1)
    if radii.min() < frame.width*.16 or radii.max() > frame.width*.32:
        return False
    if radii.max()/radii.min() > 1.45:
        return False
    angles = np.sort(np.arctan2(offsets[:,1], offsets[:,0]))
    gaps = np.diff(np.r_[angles, angles[0]+2*np.pi])
    expected = 2*np.pi/len(points)
    return bool(gaps.min() > expected*.55 and gaps.max() < expected*1.45)


def read_drop_wheel(frame, tesseract_cmd=None):
    """Read bright, isolated glyphs on Word Drop's dark disc."""
    cmd = resolve_tesseract_cmd(tesseract_cmd, required=False)
    if not cmd:
        return []
    pytesseract.pytesseract.tesseract_cmd = cmd
    gray = cv2.cvtColor(np.asarray(frame.convert("RGB")), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    bright = cv2.inRange(gray,205,255)
    candidates = []
    # Detect full rings at the plausible vertical positions before OCR.
    # This avoids spending OCR calls on clipped, incomplete wheels.
    for center_ratio in (.72,.755,.79):
        region = np.zeros_like(gray)
        cv2.ellipse(region,(round(w*.5),round(h*center_ratio)),
                    (round(w*.29),round(h*.145)),0,0,360,255,-1)
        binary = cv2.bitwise_and(bright,region)
        count,_,stats,_ = cv2.connectedComponentsWithStats(binary,8)
        boxes = []
        for x,y,bw,bh,area in stats[1:count]:
            if not (max(8,.012*w) <= bw <= .18*w and .038*h <= bh <= .10*h
                    and area >= .0003*w*h and .08 <= bw/bh <= 1.65):
                continue
            cx,cy = x+bw/2,y+bh/2
            ring = ((cx-w*.5)/(w*.29))**2+((cy-h*center_ratio)/(h*.145))**2
            if .30 <= ring <= .72:
                boxes.append((int(x),int(y),int(bw),int(bh)))
        if _valid_drop_centers([(x+bw/2,y+bh/2) for x,y,bw,bh in boxes],frame):
            candidates.append((boxes,binary))
    for boxes,binary in sorted(candidates,key=lambda item:len(item[0]),reverse=True):
        wheel = []
        for x,y,bw,bh in boxes:
            glyph = 255-binary[y:y+bh,x:x+bw]
            glyph = cv2.copyMakeBorder(cv2.resize(glyph,None,fx=2,fy=2),
                                       30,30,30,30,cv2.BORDER_CONSTANT,value=255)
            if bw/bh <= .25:
                letter = "I"
            else:
                letter = pytesseract.image_to_string(
                    glyph,config="--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                ).strip().upper()
            if not re.fullmatch("[A-Z]",letter):
                break
            wheel.append(WheelLetter(letter,x,y,bw,bh,None))
        if len(wheel) == len(boxes) and valid_drop_wheel(wheel,frame):
            return wheel
    return []


def drop_candidates(lexicon, letters, frequencies, attempted):
    """Prefer common catalog words, then other legal dictionary words."""
    words = {w for length in range(3, len(letters)+1)
             for w in lexicon.candidates(letters, length)}
    return sorted(words-attempted, key=lambda w: (
        -int(frequencies.get(w, 0)>0), -len(w), -frequencies.get(w,0), w
    ))


@dataclass
class DropSession:
    # Once entered, Word Drop owns the screen until a real transition is
    # recognized. Color/OCR hints may flicker between successful swipes.
    active: bool = False
    letters: str = ""
    count: int | None = None
    attempted: set[str] = field(default_factory=set)

    def observe(self, letters, count):
        if letters != self.letters or (self.count is not None and count > self.count):
            self.attempted.clear()
        self.letters, self.count = letters, count

    def reset(self):
        self.active = False
        self.letters = ""
        self.count = None
        self.attempted.clear()


def should_probe_word_drop(
    session: DropSession, screen_hint: bool, recovery_streak: int, initial_scan: bool
) -> bool:
    """Keep the special-mode detector armed while a Word Drop round is active."""
    return bool(session.active or screen_hint or recovery_streak > 0 or initial_scan)
