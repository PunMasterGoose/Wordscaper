"""Catalog-first play: verified wheel input without crossword reconstruction."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import time

import cv2
import numpy as np

from wordscaper.vision.level import detect_level
from wordscaper.vision.wheel import detect_wheel_letters


def exact_catalog_entry(entries, level, wheel):
    if level is None or not wheel:
        return None
    letters = Counter(g.letter for g in wheel)
    matches = [entry for entry in entries
               if entry.get("level") == level
               and Counter(str(entry.get("wheel", "")).upper()) == letters
               and entry.get("answers")
               and all(len(w) >= 3 and not (Counter(w.upper())-letters)
                       for w in entry["answers"])]
    sets = {tuple(sorted(set(w.upper() for w in e["answers"]))) for e in matches}
    return matches[0] if len(sets) == 1 else None


def complete_wheel(wheel, image):
    """Reject incomplete rings, duplicate coordinates and unrelated text."""
    if not 3 <= len(wheel) <= 8:
        return False
    h,w = image.shape[:2]
    points = np.array([g.center for g in wheel], dtype=float)
    if len(set(map(tuple, points))) != len(points):
        return False
    center = points.mean(axis=0)
    if abs(center[0]/w-.5) > .065 or not .64 < center[1]/h < .85:
        return False
    offset = points-center
    radius = np.linalg.norm(offset,axis=1)
    if radius.min() < .13*w or radius.max() > .34*w or radius.max()/radius.min() > 1.5:
        return False
    angles = np.sort(np.arctan2(offset[:,1],offset[:,0]))
    gaps = np.diff(np.r_[angles,angles[0]+2*np.pi])
    step = 2*np.pi/len(wheel)
    return bool(gaps.min() > .50*step and gaps.max() < 1.55*step)


def header_mask(image):
    h,w = image.shape[:2]
    crop = image[round(.065*h):round(.110*h),round(.32*w):round(.68*w)]
    return crop.min(axis=2) > 205


def same_header(reference, image):
    if reference.shape != image.shape:
        return False
    a,b = header_mask(reference),header_mask(image)
    union = np.count_nonzero(a|b)
    return bool(union >= 60 and np.count_nonzero(a&b)/union >= .78)


def green_squares(image):
    """Find square saturated-green faces, not general green pixels or text."""
    h,w = image.shape[:2]
    top,bottom = round(.12*h),round(.59*h)
    hsv = cv2.cvtColor(image[top:bottom],cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv,(50,165,135),(75,255,255))
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    squares = []
    for contour in contours:
        x,y,bw,bh = cv2.boundingRect(contour)
        if not (.045*w <= bw <= .26*w and .045*w <= bh <= .26*w
                and .82 <= bw/bh <= 1.22
                and cv2.contourArea(contour) >= .79*bw*bh):
            continue
        if np.mean(mask[y:y+bh,x:x+bw] != 0) < .48:
            continue
        squares.append((x+bw/2,y+top+bh/2,(bw+bh)/2))
    return squares


def newly_green(before, after):
    """Only count newly occupied square positions; existing tiles do not count."""
    return [p for p in after if not any(
        abs(p[0]-q[0]) <= max(p[2],q[2])*.38
        and abs(p[1]-q[1]) <= max(p[2],q[2])*.38 for q in before)]


def stable_new_squares(before, first, second, max_new):
    a,b = newly_green(before,first), newly_green(before,second)
    if not (1 <= len(b) <= max_new and len(a) == len(b)):
        return False
    return all(any(abs(p[0]-q[0]) < p[2]*.25 and abs(p[1]-q[1]) < p[2]*.25
                   and .75 <= q[2]/p[2] <= 1.25 for q in a) for p in b)


@dataclass
class BankFirstState:
    level: int | None = None
    attempted: set[str] = field(default_factory=set)
    confirmed: set[str] = field(default_factory=set)
    exhausted: bool = False

    def observe(self, level):
        if level != self.level:
            self.level = level
            self.attempted.clear()
            self.confirmed.clear()
            self.exhausted = False

    def reset(self):
        self.level = None
        self.attempted.clear()
        self.confirmed.clear()
        self.exhausted = False


def play_bank_first(native, frame, entries, state, *, guard, tesseract_cmd,
                    to_bgr, same_surface, build_path, completion_level):
    """Return (handled, progressed, latest_frame); fallback after one pass.

    No blind word confirmation: the same level must gain one or more stable
    green tile faces, or the game must show that level's completion screen.
    Unknown outcomes are not marked confirmed.
    """
    start = time.perf_counter()
    reference = to_bgr(frame)
    level = detect_level(reference,tesseract_cmd=tesseract_cmd)
    if level is None:
        return False,False,frame
    state.observe(level)
    if state.exhausted or not any(e.get("level") == level for e in entries):
        return False,False,frame
    wheel = detect_wheel_letters(reference,tesseract_cmd=tesseract_cmd)
    entry = exact_catalog_entry(entries,level,wheel)
    if entry is None or not complete_wheel(wheel,reference):
        return False,False,frame
    words = set(w.upper() for w in entry["answers"])
    pending = sorted(words-state.attempted-state.confirmed,key=lambda w:(-len(w),w))
    if not pending:
        state.exhausted = True
        return False,False,frame
    print(f"Bank-first: Level {level} ({entry.get('pack')}) | "
          f"{len(pending)} known answers | lookup {time.perf_counter()-start:.2f}s.",flush=True)
    progress = False
    latest = frame
    for word in pending:
        guard()
        before = native.capture()
        image = to_bgr(before)
        if not same_header(reference,image) or not same_surface(reference,image,wheel,None):
            return True,progress,before
        before_green = green_squares(image)
        state.attempted.add(word)
        print(f"Bank-first submitting {word}.",flush=True)
        native.swipe_points(before,build_path(word,wheel),guard=guard)
        deadline = time.monotonic()+2.2
        latest = before
        previous = None
        accepted = False
        while time.monotonic() < deadline:
            guard()
            fresh = native.capture_fresh(latest,timeout=.30)
            if fresh is None:
                time.sleep(.04)
                continue
            latest = fresh
            current = to_bgr(fresh)
            if not same_header(reference,current):
                if completion_level(fresh,tesseract_cmd) == level:
                    state.confirmed.add(word)
                    state.exhausted = True
                    print(f"Bank-first: Level {level} complete.",flush=True)
                    return True,True,fresh
                # Could be a transient animation or popup. Don't swipe again.
                previous = None
                continue
            squares = green_squares(current)
            if previous is not None and stable_new_squares(before_green,previous,squares,len(word)):
                accepted = True
                break
            previous = squares
        if accepted:
            state.confirmed.add(word)
            progress = True
            print(f"Bank-first confirmed {word}; {len(state.confirmed)}/{len(words)} this session.",flush=True)
        else:
            print(f"Bank-first: {word} not confirmed (possibly already filled); no repeat in fast pass.",flush=True)
            # Never reuse coordinates after an unrecognized transition.
            if not same_header(reference,to_bgr(latest)):
                return True,progress,latest
        time.sleep(.12)
    state.exhausted = True
    print("Bank-first pass finished. Checking results or using geometry fallback for unresolved entries.",flush=True)
    return True,progress,latest
