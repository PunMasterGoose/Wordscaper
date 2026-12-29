"""Bounded, visually verified fallback for malformed grids or catalog variants."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import time

import numpy as np

from wordscaper.device.bank_first import (
    board_anchors, complete_wheel, same_identity, changed_wheel_labels,
    stable_new_squares, visible_green_squares, _event_boxes, _event_ready, exact_catalog_entry,
)
from wordscaper.solver.answer_bank import completed_slot_words, entries_for_wheel, entries_for_level
from wordscaper.vision.wheel import detect_wheel_letters


def verify_catalog_recovery_wheel(image,wheel,entries,level,*,bank=None,
                                  same_surface=None,tesseract_cmd=None):
    """A known numbered level must not downgrade to a dictionary queue.

    An exact live wheel is sufficient. Otherwise restore a prior catalog
    wheel only while its physical glyph pixels are still verified, or read
    the glyphs independently. Never substitute a letter by catalog guess.
    """
    if level is None or not entries_for_level(entries,level):
        return wheel
    if complete_wheel(wheel,image) and exact_catalog_entry(entries,level,wheel):
        return wheel
    if (bank is not None and bank.level==level and bank.reference is not None
            and complete_wheel(bank.wheel,image) and exact_catalog_entry(entries,level,bank.wheel)
            and same_surface is not None and same_surface(bank.reference,image,bank.wheel,None)):
        print(f"Catalog wheel recovery: retained verified glyphs for LEVEL {level}.",flush=True)
        return list(bank.wheel)
    try:
        fresh=detect_wheel_letters(image,tesseract_cmd=tesseract_cmd,
                                   force_individual=True,require_ring=True)
    except (ValueError,RuntimeError,OSError):
        return None
    if complete_wheel(fresh,image) and exact_catalog_entry(entries,level,fresh):
        print(f"Catalog wheel recovery: independently reread LEVEL {level}.",flush=True)
        return fresh
    return None


def rank_wheel_candidates(letters, layout, entries, lexicon, frequencies, *, bank_answers=None):
    """Use catalog/patterns as ordering hints, never as proof of completion."""
    letters = "".join(sorted(letters.upper()))
    available = Counter(letters)
    known = {word.upper() for entry in entries_for_wheel(entries, letters)
             for word in entry.get("answers",[])
             if 2 <= len(word) <= len(letters) and not (Counter(word.upper())-available)}
    # Include two-letter words only when the actual scan/catalog suggests them.
    min_length = 2 if (any(s.length == 2 for s in layout.slots)
                       or any(len(w) == 2 for w in known)) else 3
    if bank_answers is not None:
        known={str(word).upper() for word in bank_answers}
        candidates=known
    else:
        candidates=known | {word for length in range(min_length,len(letters)+1)
                            for word in lexicon.candidates(letters,length)}
    observed = completed_slot_words(layout)
    patterns = [tuple(layout.tiles[c].letter if layout.tiles[c].filled else None
                      for c in slot.cells)
                for slot in layout.slots if min_length <= slot.length <= len(letters)
                and not all(layout.tiles[c].filled for c in slot.cells)]

    def fits(word):
        return any(len(p) == len(word) and all(a is None or a == b for a,b in zip(p,word))
                   for p in patterns)

    ranked = sorted(candidates,key=lambda w: (
        w in observed, w not in known, not fits(w),
        -frequencies.get(w,0), -len(w), w,
    ))
    return ranked,observed


@dataclass
class WheelRecoveryState:
    level: int | None = None
    letters: str = ""
    reference: np.ndarray | None = field(default=None,repr=False)
    wheel: list = field(default_factory=list)
    anchors: list = field(default_factory=list,repr=False)
    ranked: list[str] = field(default_factory=list)
    observed: set[str] = field(default_factory=set)
    attempts: dict[str,int] = field(default_factory=dict)
    confirmed: set[str] = field(default_factory=set)
    completed: bool = False
    exhausted_at: float | None = None
    layout: object | None = field(default=None,repr=False)
    consecutive_misses: int = 0
    rechecked: bool = False
    session: object = None
    record: object = None

    def reset(self):
        self.record = None
        self.level = None
        self.letters = ""
        self.reference = None
        self.wheel.clear()
        self.anchors.clear()
        self.ranked.clear()
        self.observed.clear()
        self.attempts.clear()
        self.confirmed.clear()
        self.completed = False
        self.exhausted_at = None
        self.layout = None
        self.consecutive_misses = 0
        self.rechecked = False

    def needs_recheck(self):
        return self.layout is not None and self.consecutive_misses >= 4 and not self.rechecked

    def pending(self):
        if self.completed:
            return []
        # One first pass through the plausible pool, then one bounded retry
        # for unconfirmed words. Visible completed strings come last.
        return sorted((w for w in self.ranked
                       if w not in self.confirmed and self.attempts.get(w,0) < 2),
                      key=lambda w:(self.attempts.get(w,0),w in self.observed))

    def matches(self,image,same_surface):
        return (not self.completed and self.reference is not None
                and bool(self.anchors) and same_identity(
                    self,self.reference,image,same_surface))

    def prepare(self,image,wheel,layout,entries,lexicon,frequencies,level=None,
                *, bank=None, same_surface=None):
        # Four of six evenly spaced letters can pass the loose ring check.
        # Only restore omitted glyphs if every original position still
        # matches on this live frame and the numbered level agrees.
        prior_attempts = {}
        for source in (self, bank):
            if (not wheel or source is None or level is None or source.level != level
                    or source.reference is None or not source.wheel
                    or same_surface is None or len(wheel) > len(source.wheel)
                    or changed_wheel_labels(wheel, source.wheel)
                    or not same_surface(source.reference, image, source.wheel, None)):
                continue
            if len(wheel) < len(source.wheel):
                print(f"Wheel recovery: verified all {len(source.wheel)} glyphs "
                      f"after partial read of {len(wheel)}.", flush=True)
                wheel = list(source.wheel)
            # Carry attempt counts across shifting grid anchors. Only the
            # stricter geometry check below can retain confirmed words.
            for word, count in source.attempts.items():
                prior_attempts[word] = max(prior_attempts.get(word, 0), count)
        if not complete_wheel(wheel,image) or len(layout.slots) < 2:
            return False
        anchors = board_anchors(layout)
        if len(anchors) < 4:
            return False
        letters = "".join(sorted(g.letter for g in wheel))
        # Preserve attempted words on a re-observed board when both the
        # wheel and a majority of its physical tile locations still agree.
        overlap = sum(any(abs(x-a) <= max(r,ar) and abs(y-b) <= max(r,ar)
                          for a,b,ar in self.anchors) for x,y,r in anchors)
        same = (self.reference is not None and self.letters == letters
                and (self.level is None or level is None or self.level == level)
                and overlap >= .60*max(len(anchors),len(self.anchors)))
        if not same:
            self.reset()
        else:
            changed = changed_wheel_labels(self.wheel,wheel)
            self.attempts = {w:c for w,c in self.attempts.items() if not set(w) & changed}
            if changed:
                self.consecutive_misses = 0
        for word, count in prior_attempts.items():
            self.attempts[word] = max(self.attempts.get(word, 0), count)
        self.level = level if level is not None else self.level
        self.letters,self.reference,self.wheel,self.anchors = letters,image,list(wheel),anchors
        self.layout = layout
        entry=exact_catalog_entry(entries,self.level,wheel)
        if entry is None and self.level is not None and entries_for_level(entries,self.level):
            # Defensive check for callers outside the main router too.
            # A bad OCR label is not permission to use a different word pool.
            print(f"Wheel recovery: LEVEL {self.level} catalog wheel mismatch; "
                  "waiting without dictionary guesses.",flush=True)
            self.reset()
            return False
        self.record = self.session.board(self.level, letters, entry["answers"]) if self.session and entry else None
        if self.record:
            if self.session.supervisor:
                self.session.supervisor.bind(self.level,wheel,self.record)
            self.record.restore(self.attempts, self.confirmed)
        self.ranked,self.observed = rank_wheel_candidates(
            letters,layout,entries,lexicon,frequencies,
            bank_answers=entry["answers"] if entry is not None else None)
        if self.pending():
            self.exhausted_at = None
        if not same and self.ranked:
            print(f"Wheel recovery: {letters} | {len(self.ranked)} legal candidates | "
                  f"{len(anchors)} observed tile anchors. " + (f"BANK ONLY: Level {self.level}."
                  if entry is not None else "No exact level/wheel match; dictionary recovery."),
                  flush=True)
        return bool(self.ranked)


def recheck_recovery_wheel(state,image,entries,lexicon,frequencies,*,tesseract_cmd=None):
    """Interrupt repeated misses with an independent, one-time glyph reread.

    Compare actual positions as well as letters. If the result differs, require
    either an exact known wheel for the current level or a second independent
    observation before replacing routes. Keep verified words on unchanged glyphs.
    """
    if not state.needs_recheck():
        return False
    state.rechecked = True
    print("Wheel recovery: four misses; independently rechecking wheel glyphs.",flush=True)
    try:
        fresh = detect_wheel_letters(image,tesseract_cmd=tesseract_cmd,force_individual=True)
    except (ValueError,RuntimeError,OSError):
        return False
    if not complete_wheel(fresh,image) or len(fresh) != len(state.wheel):
        return False
    old = list(state.wheel)
    aligned = [min(fresh,key=lambda g:np.linalg.norm(np.subtract(g.center,p.center))) for p in old]
    if (len({g.center for g in aligned}) != len(old)
            or any(np.linalg.norm(np.subtract(a.center,b.center)) > .035*image.shape[1]
                   for a,b in zip(old,aligned))):
        return False
    if all(a.letter == b.letter for a,b in zip(old,aligned)):
        return False
    new_letters = "".join(sorted(g.letter for g in aligned))
    if not all((g.confidence or 0) >= 55 for g in aligned):
        return False
    known = any(e.get("wheel") == new_letters for e in entries_for_level(entries, state.level))
    if not known:
        if state.level is not None and entries_for_level(entries,state.level):
            return False  # never replace a verified numbered wheel with an incompatible read
        try:
            normal = detect_wheel_letters(image,tesseract_cmd=tesseract_cmd)
        except (ValueError,RuntimeError,OSError):
            return False
        if not complete_wheel(normal,image) or len(normal) != len(aligned):
            return False
        for g in aligned:
            close = min(normal,key=lambda n:np.linalg.norm(np.subtract(n.center,g.center)))
            if (close.letter != g.letter
                    or np.linalg.norm(np.subtract(close.center,g.center)) > .035*image.shape[1]):
                return False
    # Words using only unchanged glyph labels still have the same physical routes.
    changed = {a.letter for a,b in zip(old,aligned) if a.letter != b.letter}
    confirmed = {w for w in state.confirmed if not set(w) & changed}
    previous = state.letters
    layout,level = state.layout,state.level
    entry=exact_catalog_entry(entries,level,aligned)
    if not rank_wheel_candidates(new_letters,layout,entries,lexicon,frequencies,
                                 bank_answers=entry["answers"] if entry is not None else None)[0]:
        return False
    state.reset()
    if state.prepare(image,aligned,layout,entries,lexicon,frequencies,level=level):
        state.confirmed.update(confirmed)
        state.rechecked = True
        print(f"Wheel recovery corrected {previous} -> {state.letters}; rebuilt candidate queue.",flush=True)
        return True
    return False


def _anchored_squares(state,image):
    """Only trust green progress at known physical grid positions."""
    return [p for p in visible_green_squares(state,image)
            if any(abs(p[0]-x) <= max(p[2],4*r)*.38
                   and abs(p[1]-y) <= max(p[2],4*r)*.38
                   for x,y,r in state.anchors)]


def play_wheel_recovery(native,frame,state,*,guard,tesseract_cmd,to_bgr,
                        same_surface,build_path,completion_level,limit=8):
    """Try a bounded queue of dictionary words and confirm actual filled cells.

    No guessed word, bonus-word animation, timeout or exhausted queue marks a
    puzzle completed. Only a recognized completion screen can do that.
    """
    reference = to_bgr(frame)
    if not state.matches(reference,same_surface):
        return False,False,frame
    if state.record:
        limit = min(limit, 1 if state.session.stage >= 20 else 4)
    pending = state.pending()[:limit]
    if not pending:
        return False,False,frame
    progress = False
    latest = frame
    for word in pending:
        guard()
        before = native.capture()
        image = to_bgr(before)
        if not same_identity(state,reference,image,same_surface):
            return True,progress,before
        baseline = _anchored_squares(state,image)
        state.attempts[word] = state.attempts.get(word,0)+1
        print(f"Wheel recovery trying {word} ({state.attempts[word]}/2).",flush=True)
        careful = state.record and (state.attempts[word]>1 or state.session.stage>=20)
        options = dict(start_hold=.24, waypoint_hold=.10, end_hold=.28) if careful else {}
        preview = native.swipe_points(before,build_path(word,state.wheel),guard=guard,
                                      target=word,wheel=state.wheel,**options)
        if state.record:
            state.record.sent(word, state.attempts[word], preview)
        deadline = time.monotonic()+(2.2 if careful else 1.5)
        latest = before
        previous = None
        accepted = False
        next_completion_probe = 0.0
        surface_visible = True
        prior_boxes = []
        while time.monotonic() < deadline:
            guard()
            fresh = native.capture_fresh(latest,timeout=.25)
            if fresh is None:
                continue
            latest = fresh
            current = to_bgr(fresh)
            # A blank timed board can enter recovery before the first
            # completed word reveals its color. Stop the green queue.
            boxes = _event_boxes(fresh, current)
            if _event_ready(fresh, prior_boxes, boxes):
                print("Wheel recovery: stable red grid detected. Switching solvers.", flush=True)
                return True, True, fresh
            prior_boxes = boxes
            squares = _anchored_squares(state,current)
            surface_visible = same_identity(state,reference,current,same_surface,
                                            squares=squares,verifying=True)
            if not surface_visible:
                if time.monotonic() >= next_completion_probe:
                    finished = completion_level(fresh,tesseract_cmd)
                    if finished is not None and (state.level is None or state.level == finished):
                        state.level,state.completed = finished,True
                        if preview != "mismatch":
                            state.confirmed.add(word)
                        print(f"Wheel recovery: Level {finished} complete.",flush=True)
                        return True,True,fresh
                    next_completion_probe = time.monotonic()+.25
                previous = None
                continue
            if previous is not None and stable_new_squares(baseline,previous,squares,len(word)):
                accepted = True
                break
            previous = squares
        if preview == "mismatch":
            state.consecutive_misses += 1
            return True,progress,latest
        if accepted:
            if state.record:
                state.record.confirm(word)
            state.confirmed.add(word)
            state.consecutive_misses = 0
            progress = True
            reference = current
            state.reference = reference
            print(f"Wheel recovery confirmed {word}; new green grid cells.",flush=True)
        else:
            state.consecutive_misses += 1
            print(f"Wheel recovery: {word} not confirmed; moving on.",flush=True)
            # Never swipe through a popup, animation or a new puzzle.
            if not surface_visible or not same_identity(
                state,reference,to_bgr(latest),same_surface
            ):
                return True,progress,latest
            if state.needs_recheck():
                return True,progress,latest
        time.sleep(.04)
    return True,progress,latest
