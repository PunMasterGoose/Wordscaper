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
    entry: dict | None = None
    reference: np.ndarray | None = field(default=None, repr=False)
    wheel: list = field(default_factory=list)
    attempts: dict[str, int] = field(default_factory=dict)
    completed: bool = False
    stalled_scans: int = 0
    fallback_reason: str | None = None

    def defer_to_geometry(self, reason):
        """Latch geometry mode for this level; a verified new level resets it."""
        if self.entry is not None and self.fallback_reason is None:
            self.fallback_reason = reason
            print(f"Bank-first: {reason}; switching to verified crossword solver.", flush=True)

    def note_scan(self, progressed):
        """Bound retained catalog matches even when no swipe was attempted."""
        if self.entry is None or self.completed or self.fallback_reason is not None:
            return
        if self.exhausted:
            self.defer_to_geometry("known-word retry budget exhausted")
        elif progressed:
            self.stalled_scans = 0
        else:
            self.stalled_scans += 1
            if self.stalled_scans >= 2:
                self.defer_to_geometry("no confirmed progress after two scans")

    def pending(self):
        if self.entry is None or self.completed:
            return []
        return sorted(
            (w.upper() for w in self.entry["answers"]
             if w.upper() not in self.confirmed and self.attempts.get(w.upper(), 0) < 3),
            key=lambda w: (self.attempts.get(w, 0), -len(w), w),
        )

    def observe(self, level):
        if level != self.level:
            self.reset()
            self.level = level

    def reset(self):
        self.level = None
        self.attempted.clear()
        self.confirmed.clear()
        self.exhausted = False
        self.entry = self.reference = None
        self.wheel.clear()
        self.attempts.clear()
        self.completed = False
        self.stalled_scans = 0
        self.fallback_reason = None


def play_bank_first(native, frame, entries, state, **kwargs):
    """Try catalog play, but hand off to geometry after a bounded stall."""
    if state.fallback_reason is not None:
        return False, False, frame
    handled, progressed, latest = _play_bank_first(native, frame, entries, state, **kwargs)
    state.note_scan(progressed)
    if state.fallback_reason is not None:
        return False, progressed, latest
    return handled, progressed, latest


def _play_bank_first(native, frame, entries, state, *, guard, tesseract_cmd,
                    to_bgr, same_surface, build_path, completion_level, opened_level=None):
    """Return (handled, progressed, latest_frame); fallback after one pass.

    No blind word confirmation: the same level must gain one or more stable
    green tile faces, or the game must show that level's completion screen.
    Unknown outcomes are not marked confirmed.
    """
    start = time.perf_counter()
    reference = to_bgr(frame)
    # A transient header or wheel OCR failure must not erase a matched level.
    # Reuse coordinates only when both visual anchors still agree.
    if (state.entry is not None and state.reference is not None
            and same_header(state.reference,reference)
            and same_surface(state.reference,reference,state.wheel,None)):
        level,entry,wheel = state.level,state.entry,state.wheel
    else:
        level = detect_level(reference,tesseract_cmd=tesseract_cmd)
        # A freshly opened, rechecked LEVEL button supplies the number when
        # the in-game heading is obscured. Still require the exact wheel.
        if level is None and opened_level is not None:
            level = opened_level
        if level is None or not any(e.get("level") == level for e in entries):
            return False,False,frame
        wheel = detect_wheel_letters(reference,tesseract_cmd=tesseract_cmd)
        entry = exact_catalog_entry(entries,level,wheel)
        if entry is None or not complete_wheel(wheel,reference):
            return False,False,frame
        state.observe(level)
        state.entry,state.reference,state.wheel = entry,reference,list(wheel)
    words = set(w.upper() for w in entry["answers"])
    pending = state.pending()
    if not pending:
        state.exhausted = True
        return False,False,frame
    state.exhausted = False
    # If the heading was already unreadable in the matched reference, the
    # pre-swipe comparison can never pass (even on an identical frame).
    # Do not relax safety or hold this catalog match hostage.
    if not same_header(reference, reference):
        state.defer_to_geometry("in-game level heading is unreadable")
        return False, False, frame
    print(f"Bank-first: Level {level} ({entry.get('pack')}) | "
          f"{len(pending)} known answers | lookup {time.perf_counter()-start:.2f}s.",flush=True)
    progress = False
    latest = frame
    for word in pending:
        guard()
        # Animations can temporarily hide glyphs between accepted words.
        # Wait for a stable play surface rather than abandoning the queue.
        before = native.capture()
        settle = time.monotonic()+1.5
        while True:
            guard()
            image = to_bgr(before)
            if same_header(reference,image) and same_surface(reference,image,wheel,None):
                break
            if time.monotonic() >= settle:
                return True,progress,before
            time.sleep(.10)
            before = native.capture()
        before_green = green_squares(image)
        state.attempted.add(word)
        state.attempts[word] = state.attempts.get(word,0)+1
        print(f"Bank-first submitting {word}.",flush=True)
        native.swipe_points(before,build_path(word,wheel),guard=guard)
        deadline = time.monotonic()+(5.0 if len(words-state.confirmed) == 1 else 2.5)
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
                    state.exhausted = state.completed = True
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
            print(f"Bank-first: {word} not confirmed (attempt {state.attempts[word]}/3); will recheck.",flush=True)
            # Never reuse coordinates after an unrecognized transition.
            if not same_header(reference,to_bgr(latest)):
                return True,progress,latest
        time.sleep(.12)
    state.exhausted = not bool(state.pending())
    print("Bank-first pass finished. Checking results or retrying unresolved known answers.",flush=True)
    return True,progress,latest

