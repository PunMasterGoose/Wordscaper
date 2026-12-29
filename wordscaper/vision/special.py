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
from wordscaper.vision.results import _ocr
from wordscaper.vision.navigation_diagnostics import trace_navigation
from wordscaper.vision.navigation_ocr import read_navigation_pixels


def _read(frame, bounds, cmd, *, digits=False, white_only=False):
    w, h = frame.size
    x, y, x2, y2 = bounds
    crop = np.asarray(frame.crop((round(x*w), round(y*h), round(x2*w), round(y2*h))).convert("RGB"))
    if white_only:
        # A tightly trimmed white-ink mask keeps the moving entrance rim and
        # background out of OCR, including the BONUS LEVEL wording variant.
        mask = crop.min(axis=2) >= 205
        if not .012 < mask.mean() < .65:
            return ""
        return _ocr(mask,cmd,psm=7)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    mask = cv2.inRange(gray, 205, 255)
    if not .012 < np.mean(mask != 0) < .65:
        return ""
    mask = 255-mask
    mask = cv2.resize(mask, None, fx=3 if digits else 2, fy=3 if digits else 2)
    # Keep the existing character whitelist, but avoid pytesseract's
    # unbounded default wait and Windows command-line splitting.
    allowed = ("0123456789" if digits
               else "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")
    return "".join(read_navigation_pixels(cmd,mask,psm=10 if digits else 7,
                                           whitelist=allowed).upper().split())



# The home button moves with banner/layout changes. Keep both label crops
# together so OCR cannot accidentally pair words from unrelated controls.
_ENTRY_LAYOUTS = (
    ((.27,.71,.73,.76),(.32,.76,.69,.79),.735),
    ((.29,.685,.71,.717),(.32,.73,.69,.76),.701),
)


def _green_mask(frame, bounds):
    w,h=frame.size
    x,y,x2,y2=bounds
    hsv=np.asarray(frame.crop((round(x*w),round(y*h),round(x2*w),round(y2*h))).convert("HSV"))
    hue,saturation,value=hsv.transpose(2,0,1)
    return ((hue>=round(58*255/180)) & (hue<=round(95*255/180))
            & (saturation>=150) & (value>=150))


def _entry_green_score(frame, bounds):
    return float(_green_mask(frame,bounds).mean())


def entry_button_boxes(frame):
    """Find the complete two-tier green entrance, without a fixed height.

    Group the sparse green upper outline and filled lower tab together.
    Exact text on BOTH tiers is still required for an actionable entrance.
    """
    w,h=frame.size
    if w>=h:
        return []
    bounds=(.20,.60,.80,.90)
    x0,y0=round(bounds[0]*w),round(bounds[1]*h)
    mask=_green_mask(frame,bounds)
    rows=np.flatnonzero(mask.sum(axis=1)>=.022*w)
    if not len(rows):
        return []
    starts=np.r_[0,np.flatnonzero(np.diff(rows)>round(.020*h))+1]
    ends=np.r_[starts[1:],len(rows)]
    boxes=[]
    for i,j in zip(starts,ends):
        top,bottom=int(rows[i]),int(rows[j-1])+1
        bh=bottom-top
        if not .060*h<=bh<=.125*h:
            continue
        strip=mask[top:bottom]
        cols=np.flatnonzero(strip.sum(axis=0)>=max(2,round(.025*bh)))
        if not len(cols):
            continue
        left,right=int(cols[0]),int(cols[-1])+1
        bw=right-left
        if not (.38*w<=bw<=.59*w and 1.9<=bw/bh<=3.8
                and abs((left+right)/2+x0-w/2)<=.05*w
                and .12<=strip[:,left:right].mean()<=.97):
            continue
        boxes.append((left+x0,top+y0,bw,bh))
    return sorted(boxes,key=lambda b:b[2]*b[3],reverse=True)


def _button_layout(frame, box):
    x,y,bw,bh = box
    w,h = frame.size
    def bounds(a,b,c,d):
        return ((x+a*bw)/w,(y+b*bh)/h,(x+c*bw)/w,(y+d*bh)/h)
    return (bounds(.055,.12,.945,.48),bounds(.17,.65,.83,.92),
            (y+.32*bh)/h)


def _label_band(frame,bounds):
    """Cheap evidence of a narrow white text line; solid scenery is not text."""
    w,h=frame.size
    x,y,x2,y2=bounds
    mask=np.asarray(frame.crop((round(x*w),round(y*h),round(x2*w),round(y2*h))).convert("RGB")).min(axis=2)>=205
    if not mask.size or not .02<mask.mean()<.43:
        return False
    cols=mask.sum(axis=0)
    # A text line has several separated groups of bright strokes.
    present=cols>=max(2,round(.14*mask.shape[0]))
    starts=np.count_nonzero(np.diff(np.r_[False,present].astype(np.int8))==1)
    return bool(starts>=4)


def special_screen_hints(frame):
    """OCR scheduling hints derived from control/text structure, never scenery.

    Actual routing requires the complete counter, or both entrance labels.
    """
    counter=any(_label_band(frame,bounds) for bounds in (
        (.31,.136,.69,.156),(.30,.14,.70,.165),(.31,.144,.69,.163)))
    layouts=[_button_layout(frame,box) for box in entry_button_boxes(frame)]
    layouts.extend(_ENTRY_LAYOUTS)
    entrance=any(_label_band(frame,upper) and _label_band(frame,lower)
                 and _entry_green_score(frame,lower)>.15
                 for upper,lower,_ in layouts)
    return bool(counter),bool(entrance)


@trace_navigation("Word Drop counter")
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


@trace_navigation("Word Drop entrance")
def word_drop_entry(frame, tesseract_cmd=None):
    """Two independent button labels guard the tap on the home screen."""
    cmd = resolve_tesseract_cmd(tesseract_cmd, required=False)
    if not cmd or frame.width >= frame.height:
        return None
    # Prefer the live contour: tight text crops avoid animated sparkles
    # and background detail. Retain historical layouts as a fallback.
    layouts = [_button_layout(frame,box) for box in entry_button_boxes(frame)]
    layouts += sorted(_ENTRY_LAYOUTS,
                      key=lambda item: (_label_band(frame,item[0]) and _label_band(frame,item[1]),
                                        _entry_green_score(frame,item[1])),reverse=True)
    for upper,lower,center_y in layouts:
        # Animated outlines can OCR as pipes, braces or other punctuation
        # on either edge of otherwise exact labels. Do not strip letters
        # or digits, and never accept a substring or a fuzzy label match.
        heading = _read(frame,upper,cmd,white_only=True)
        heading = re.sub(r"^[^A-Z0-9]+|[^A-Z0-9]+$", "", heading)
        if heading not in {"SPECIALPUZZLE","BONUSLEVEL"}:
            continue
        label = _read(frame,lower,cmd,white_only=True)
        label = re.sub(r"^[^A-Z0-9]+|[^A-Z0-9]+$", "", label)
        if label != "WORDDROP":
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
                    glyph,timeout=4,config="--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ"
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

