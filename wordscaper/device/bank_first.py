"""Catalog-first play: verified wheel input without crossword reconstruction."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import time

import cv2
import numpy as np
from PIL import Image
from wordscaper.device.native_ios import PreviewCheck
from wordscaper.device.catalog_paths import CatalogPaths

from wordscaper.vision.level import detect_level
from wordscaper.vision.red_crossword import red_boxes, red_layout, _filled_color, catalog_light_layout, infer_light_catalog_level
from wordscaper.vision.wheel import detect_wheel_letters, valid_wheel_ring
from wordscaper.vision.grid import detect_grid
from wordscaper.solver.answer_bank import near_catalog_entry, completed_slot_words, entries_for_level


def _event_boxes(frame, bgr):
    """Cheap color prefilter followed by the router's square detector."""
    h,w = bgr.shape[:2]
    sample = bgr[round(.13*h):round(.60*h):5, ::5, ::-1]
    if not sample.size or _filled_color(sample).mean() < .002:
        return []
    return red_boxes(frame)


def _event_ready(frame, previous, boxes):
    if len(previous) < 3 or len(boxes) < 3:
        return False
    stable = sum(any(abs(x-a) <= size*.14 and abs(y-b) <= size*.14
                     and abs(size-side) <= size*.18 for a,b,side,_ in previous)
                 for x,y,size,_ in boxes)
    return stable >= 3 and red_layout(frame, boxes, timed=False) is not None


def exact_catalog_entry(entries, level, wheel):
    if level is None or not wheel:
        return None
    letters = Counter(g.letter for g in wheel)
    matches = [entry for entry in entries_for_level(entries, level)
               if Counter(str(entry.get("wheel", "")).upper()) == letters
               and entry.get("answers")
               and all(len(w) >= 3 and not (Counter(w.upper())-letters)
                       for w in entry["answers"])]
    sets = {tuple(sorted(set(w.upper() for w in e["answers"]))) for e in matches}
    return matches[0] if len(sets) == 1 else None


def complete_wheel(wheel, image):
    """Reject incomplete rings, duplicate coordinates and unrelated text."""
    return valid_wheel_ring([g.center for g in wheel],image.shape)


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


def board_anchors(layout):
    """Retain observed tile patches, without assuming any slot arrangement."""
    return [(int(t.center[0]), int(t.center[1]),
             max(3, min(t.width,t.height)//4))
            for t in layout.tiles.values()]


def same_board(reference, current, anchors, squares=()):
    """Confirm the physical play surface despite changed crossword colors.

    Fresh frames must retain most observed tile faces at the same positions.
    A verified saturated-green square may replace a previously pale face.
    This does not depend on OCR of the level heading or a perfect grid.
    """
    if reference.shape != current.shape or len(anchors) < 4:
        return False
    height,width = current.shape[:2]
    matched = 0
    for x,y,r in anchors:
        if not (r <= x < width-r and r <= y < height-r):
            continue
        a = reference[y-r:y+r:2,x-r:x+r:2].astype(np.int16)
        b = current[y-r:y+r:2,x-r:x+r:2].astype(np.int16)
        if np.mean(np.abs(a-b)) <= 22 or any(
            abs(x-gx) <= size*.35 and abs(y-gy) <= size*.35
            and .5 <= size/(4*r) <= 1.7
            for gx,gy,size in squares
        ):
            matched += 1
    return matched >= max(4, int(np.ceil(len(anchors)*.65)))


def visible_green_squares(state, image):
    """Combine contour detection with actual tile-face samples on anchored boards.

    Adjacent green cells can merge into a non-square contour; count the
    individual observed tile centers anyway, using their central color.
    """
    squares = list(green_squares(image))
    h,w = image.shape[:2]
    for x,y,r in state.anchors:
        if not (r <= x < w-r and r <= y < h-r):
            continue
        patch = image[y-r:y+r:2,x-r:x+r:2].astype(np.int16)
        b,g,red = patch[:,:,0],patch[:,:,1],patch[:,:,2]
        if np.mean((g >= 140) & (g-b >= 35) & (g-red >= 35)) < .45:
            continue
        if not any(abs(x-gx) <= max(size,4*r)*.38 and
                   abs(y-gy) <= max(size,4*r)*.38 for gx,gy,size in squares):
            squares.append((x,y,4*r))
    return squares


def same_identity(state, reference, current, same_surface, *, squares=None,
                  verifying=False):
    # Preserve the existing heading check during animations on normal
    # numbered boards. Headerless boards need both physical anchors.
    if (not verifying or state.anchors) and not same_surface(reference,current,state.wheel,None):
        return False
    if state.anchors:
        # Most consecutive frames retain the majority of tile patches.
        # Avoid a whole-grid contour pass unless color changes require it.
        if squares is None and same_board(reference,current,state.anchors):
            return True
        return same_board(reference,current,state.anchors,
                          visible_green_squares(state,current) if squares is None else squares)
    return same_header(reference,current)


def changed_wheel_labels(old, new):
    """Old glyph labels whose physical assignment no longer agrees."""
    return {a.letter for a in old if not any(
        a.letter == b.letter and abs(a.center[0]-b.center[0]) <= 8
        and abs(a.center[1]-b.center[1]) <= 8 for b in new)}



@dataclass
class VerifiedBoardWords:
    """Share confirmed words and retry budgets across regular solvers."""
    reference: np.ndarray | None = field(default=None, repr=False)
    wheel: list = field(default_factory=list)
    anchors: list = field(default_factory=list)
    words: set[str] = field(default_factory=set)
    attempts: dict[str, int] = field(default_factory=dict)

    def reset(self):
        self.reference = None
        self.wheel.clear()
        self.anchors.clear()
        self.words.clear()
        self.attempts.clear()

    def matches(self, image, same_surface):
        return (self.reference is not None and bool(self.anchors)
                and same_identity(self,self.reference,image,same_surface))

    def matching(self, image, same_surface, wheel=None):
        if not self.matches(image,same_surface):
            return set()
        changed = changed_wheel_labels(self.wheel,wheel) if wheel is not None else set()
        return {word for word in self.words if not set(word) & changed}

    def matching_attempts(self, image, same_surface, wheel=None):
        if not self.matches(image,same_surface):
            return {}
        changed = changed_wheel_labels(self.wheel,wheel) if wheel is not None else set()
        return {w:c for w,c in self.attempts.items() if not set(w) & changed}

    def merge(self, image, wheel, anchors, confirmed, attempts, same_surface):
        if image is None or not anchors or not wheel:
            return
        same = self.matches(image,same_surface)
        changed = changed_wheel_labels(self.wheel,wheel) if same else set()
        prior = {w for w in self.words if not set(w) & changed} if same else set()
        counts = {w:c for w,c in self.attempts.items() if not set(w) & changed} if same else {}
        for word,count in attempts.items():
            counts[word] = max(counts.get(word,0),count)
        self.reference,self.wheel,self.anchors = image,list(wheel),list(anchors)
        self.words = prior | set(confirmed)
        self.attempts = counts

    def remember(self, image, wheel, layout, word, same_surface):
        self.merge(image,wheel,board_anchors(layout),{word},{},same_surface)


def bank_navigation_ready(state, image, same_surface):
    """A catalog may be a subset of the live variant. Don't wait for results
    when the same verified board still has visibly unfinished tile anchors."""
    if state.completed:
        return True
    if not state.entry or not set(w.upper() for w in state.entry["answers"]) <= state.confirmed:
        return False
    if state.anchors and state.reference is not None:
        squares = visible_green_squares(state,image)
        if same_identity(state,state.reference,image,same_surface,squares=squares):
            missing = sum(not any(abs(x-a) <= size*.38 and abs(y-b) <= size*.38
                                  for a,b,size in squares) for x,y,r in state.anchors)
            if missing >= 2:
                state.defer_to_geometry("catalog answers finished but live crossword still has unfilled tiles")
                return False
    return True


@dataclass
class BankFirstState:
    level: int | None = None
    attempted: set[str] = field(default_factory=set)
    confirmed: set[str] = field(default_factory=set)
    exhausted: bool = False
    entry: dict | None = None
    reference: np.ndarray | None = field(default=None, repr=False)
    wheel: list = field(default_factory=list)
    anchors: list = field(default_factory=list, repr=False)
    attempts: dict[str, int] = field(default_factory=dict)
    completed: bool = False
    stalled_scans: int = 0
    fallback_reason: str | None = None
    session: object = None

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
            # The last accepted word normally opens the results screen.
            # Preserve a successful pass so the runner can enter navigation.
            if progressed and set(w.upper() for w in self.entry["answers"]) <= self.confirmed:
                self.stalled_scans = 0
                return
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
        self.anchors.clear()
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
                    to_bgr, same_surface, build_path, completion_level, opened_level=None,
                    observed_layout=None, observed_wheel=None, wheel_cache=None,
                    previously_confirmed=(), observation=None, previously_attempted=None,
                    previous_attempt_wheel=None):
    """Return (handled, progressed, latest_frame); fallback after one pass.

    No blind word confirmation: the same level must gain one or more stable
    green tile faces, or the game must show that level's completion screen.
    Unknown outcomes are not marked confirmed.
    """
    start = time.perf_counter()
    if observation is not None and not observation.accepts(frame):
        raise ValueError("Catalog observation belongs to another capture.")
    reference = observation.image if observation is not None else to_bgr(frame)
    def observe(key, read):
        return observation.read(key, read) if observation is not None else read()
    # Reuse only a confirmed physical board and wheel, not a cached
    # answer set by itself. Headerless catalog matches use tile anchors.
    if (state.entry is not None and state.reference is not None
            and same_identity(state,state.reference,reference,same_surface)):
        level,entry,wheel = state.level,state.entry,state.wheel
    else:
        heading_level = (observe("level", lambda: detect_level(reference,tesseract_cmd=tesseract_cmd))
                         if opened_level is None else None)
        # A freshly rechecked and tapped numbered button is stronger evidence
        # than a single noisy heading OCR (e.g. 59 read as 39). The exact wheel
        # must still independently agree with the catalog.
        level = opened_level if opened_level is not None else heading_level
        layout = observed_layout
        if opened_level is None and level is not None and not entries_for_level(entries, level):
            return False,False,frame
        wheel = (observed_wheel if observed_wheel is not None else
                 observe("wheel.strict", lambda: detect_wheel_letters(
                     reference,tesseract_cmd=tesseract_cmd,cache=wheel_cache,require_ring=True)))
        if not complete_wheel(wheel,reference):
            return False,False,frame
        letters = "".join(sorted(g.letter for g in wheel))
        light_level = None
        def light_fallback():
            candidate=observe("grid.catalog_light",lambda: catalog_light_layout(Image.fromarray(reference[:,:,::-1])))
            verified=infer_light_catalog_level(entries,letters,candidate,level)
            return (candidate,verified) if verified is not None else (None,None)
        if level is None and layout is None:
            # On a restart mid-level, the level OCR may be absent. A real
            # crossword geometry must exist before trying a wheel-only lookup.
            try:
                layout = observe("grid", lambda: detect_grid(reference))
            except ValueError:
                layout,light_level=light_fallback()
                if layout is None:
                    return False,False,frame
        if light_level is not None:
            level=light_level
        if level is None:
            entry = near_catalog_entry(entries,letters,layout)
            if entry is None:
                return False,False,frame
            level = entry["level"]
        else:
            entry = exact_catalog_entry(entries,level,wheel)
            if entry is None and opened_level is not None:
                # A misread home digit (439 read as 432) otherwise poisons
                # every subsequent rescan. Require live heading AND exact ring.
                heading_level = observe("level", lambda: detect_level(
                    reference, tesseract_cmd=tesseract_cmd))
                entry = exact_catalog_entry(entries, heading_level, wheel)
                if entry is not None:
                    print(f"Catalog: corrected LEVEL {level} to {heading_level} from heading and wheel.", flush=True)
                    level = heading_level
                    previously_confirmed, previously_attempted = (), None
            if entry is None:
                return False,False,frame
        if state.level == level and state.wheel:
            changed = changed_wheel_labels(state.wheel,wheel)
            state.attempts = {w:c for w,c in state.attempts.items() if not set(w) & changed}
        state.observe(level)
        state.entry,state.reference,state.wheel = entry,reference,list(wheel)
        state.anchors = []
        # A verified opened-level button is useful identity evidence, but
        # cannot make an unreadable header usable for frame comparison.
        if previous_attempt_wheel is not None:
            changed = changed_wheel_labels(previous_attempt_wheel,wheel)
            previously_confirmed = {w for w in previously_confirmed if not set(w) & changed}
        state.confirmed.update(set(previously_confirmed) & set(w.upper() for w in entry["answers"]))
        if observed_layout is not None:
            state.confirmed.update(completed_slot_words(observed_layout) & set(w.upper() for w in entry["answers"]))
        if state.pending():
            header_good = heading_level == level and same_header(reference,reference)
            if layout is None:
                try:
                    layout = observe("grid", lambda: detect_grid(reference))
                except ValueError:
                    if not header_good:
                        layout,light_level=light_fallback()
                    if layout is None and not header_good and opened_level is not None:
                        # A freshly opened level previously skipped heading OCR
                        # entirely, even when grid extraction needed a fallback.
                        # Verify the real header before abandoning an exact wheel.
                        header_good = (observe("level", lambda: detect_level(
                            reference,tesseract_cmd=tesseract_cmd)) == level
                                       and same_header(reference,reference))
                    if not header_good and layout is None:
                        state.defer_to_geometry("heading unreadable and no crossword anchors found")
                        return False,False,frame
            if layout is not None:
                anchors = board_anchors(layout)
                if len(anchors) >= 4:
                    # A known level plus exact wheel identifies a valid word
                    # pool even if the actual crossword is a different variant.
                    # Anchor-based green checks still prove each individual word.
                    state.anchors = anchors
                    if not header_good:
                        count = entry.get("tile_count") or "?"
                        print(f"Bank-first: Level {level} exact wheel {letters} and "
                              f"{layout.occupied_count}/{count} visible tiles; "
                              "using physical board anchors.",flush=True)
                elif not header_good:
                    state.defer_to_geometry("heading unreadable and catalog board evidence insufficient")
                    return False,False,frame
    words = set(w.upper() for w in entry["answers"])
    if previous_attempt_wheel is not None:
        changed = changed_wheel_labels(previous_attempt_wheel,wheel)
        previously_confirmed = {w for w in previously_confirmed if not set(w) & changed}
    state.confirmed.update(set(previously_confirmed) & words)
    if previously_attempted:
        changed = changed_wheel_labels(previous_attempt_wheel,wheel) if previous_attempt_wheel is not None else set()
        for word,count in previously_attempted.items():
            if word in words and not set(word) & changed:
                state.attempts[word] = max(state.attempts.get(word,0),count)
    record = state.session.board(level, (g.letter for g in wheel), words) if state.session else None
    if record:
        if state.session.supervisor:
            state.session.supervisor.bind(level,wheel,record)
        record.restore(state.attempts, state.confirmed)
    pending = state.pending()
    if not pending:
        state.exhausted = True
        return False,False,frame
    state.exhausted = False
    print(f"Bank-first: Level {level} ({entry.get('pack')}) | "
          f"{len(pending)} known answers | lookup {time.perf_counter()-start:.2f}s.",flush=True)
    progress = False
    latest = frame
    clean_streak = 0
    paths = CatalogPaths()
    for index, word in enumerate(pending):
        # Re-enter the screen router every four catalog inputs. This also
        # prevents one long round from starving navigation and the watchdog.
        if record and index >= (1 if state.session.stage >= 20 else 4):
            return True,progress,latest
        word_start = time.perf_counter()
        guard()
        # Animations can temporarily hide glyphs between accepted words.
        # Wait for a stable play surface rather than abandoning the queue.
        before = native.capture()
        settle = time.monotonic()+1.5
        while True:
            guard()
            image = to_bgr(before)
            # A delayed event animation may finish between submissions.
            boxes = _event_boxes(before,image)
            if len(boxes) >= 3 and red_layout(before,boxes,timed=False) is not None:
                print("Bank-first: red board visible before swipe; returning to event detection.",flush=True)
                return True,progress,before
            before_green = visible_green_squares(state,image) if state.anchors else None
            if same_identity(state,reference,image,same_surface,squares=before_green):
                break
            if time.monotonic() >= settle:
                return True,progress,before
            time.sleep(.10)
            before = native.capture()
        if before_green is None:
            before_green = visible_green_squares(state,image)
        state.attempted.add(word)
        state.attempts[word] = state.attempts.get(word,0)+1
        print(f"Bank-first submitting {word}.",flush=True)
        if not paths.key:
            paths.prepare(level, wheel, pending, build_path)
        swipe_start = time.perf_counter()
        precision = state.attempts[word] > 1 or bool(record and (
            state.session.stage >= 20 or len(words-state.confirmed) <= 1))
        options = dict(start_hold=.24, waypoint_hold=.10, end_hold=.28) if precision and record else {}
        preview = native.swipe_points(before, paths.take(word, wheel, build_path), guard=guard,
                            target=word, wheel=wheel, accelerate=clean_streak>=2 and not precision,
                            fast=not precision, **options)
        if record:
            record.sent(word, state.attempts[word], preview)
        selection = PreviewCheck(native, word, preview)
        verify_start = time.perf_counter()
        deadline = time.monotonic()+(2.0 if len(words-state.confirmed) == 1 else 1.4)
        if precision and record:
            deadline += .6
        latest = before
        previous = None
        accepted = False
        next_completion_probe = 0.0
        prior_boxes = []
        extended_event_check = False
        while time.monotonic() < deadline:
            guard()
            fresh = native.capture_fresh(latest,timeout=.30)
            if fresh is None:
                # capture_fresh already waited for a new frame.
                continue
            latest = fresh
            selection.observe(fresh)
            if record:
                record.previews[word] = selection.verdict
            current = to_bgr(fresh)
            # Blank event boards can enter catalog play. Stop the green
            # queue immediately once two frames prove a red grid. The
            # board advanced, but the submitted word is still unverified.
            boxes = _event_boxes(fresh,current)
            if _event_ready(fresh,prior_boxes,boxes):
                print(f"Bank-first: red board after {word} in "
                      f"{time.perf_counter()-verify_start:.2f}s; switching to event solver.",flush=True)
                return True,True,fresh
            prior_boxes = boxes
            if len(boxes) >= 3:
                # A disappearing wheel can launch expensive results OCR
                # while the first red word is animating. Sample once more
                # before that probe, even near the verification deadline.
                if not extended_event_check:
                    extended_event_check = True
                    deadline = max(deadline, time.monotonic() + .25)
                    previous = None
                    continue
            squares = visible_green_squares(state,current)
            if not same_identity(state,reference,current,same_surface,squares=squares,verifying=True):
                if time.monotonic() >= next_completion_probe:
                    if completion_level(fresh,tesseract_cmd) == level:
                        if preview != "mismatch":
                            state.confirmed.add(word)
                        state.exhausted = state.completed = True
                        print(f"Bank-first: Level {level} complete.",flush=True)
                        return True,True,fresh
                    next_completion_probe = time.monotonic()+.25
                # Could be a transient animation or popup. Don't swipe again.
                previous = None
                continue
            if previous is not None and stable_new_squares(before_green,previous,squares,len(word)):
                accepted = True
                break
            previous = squares
        clean_streak = clean_streak+1 if accepted and selection.verdict == "match" and state.attempts[word]==1 else 0
        print(f"Word timing {word}: ready {swipe_start-word_start:.2f}s | "
              f"swipe {verify_start-swipe_start:.2f}s | verify {time.perf_counter()-verify_start:.2f}s",flush=True)
        if selection.verdict == "mismatch" or preview == "mismatch":
            state.defer_to_geometry("selection differs from target; rereading live crossings")
            return True,progress,latest
        if accepted:
            if record:
                record.confirm(word)
            state.confirmed.add(word)
            progress = True
            # Settle against the latest visually confirmed board so several
            # newly green cells do not gradually invalidate the initial anchor.
            reference = current
            state.reference = reference
            print(f"Bank-first confirmed {word}; {len(state.confirmed)}/{len(words)} this session.",flush=True)
        else:
            print(f"Bank-first: {word} not confirmed; moving on.",flush=True)
            # Never reuse coordinates after an unrecognized transition.
            if not same_identity(state,reference,to_bgr(latest),same_surface):
                return True,progress,latest
        if not accepted:
            time.sleep(.12)
    state.exhausted = not bool(state.pending())
    unresolved = words - state.confirmed
    if unresolved and all(state.attempts.get(w,0) >= 1 for w in unresolved):
        state.defer_to_geometry("first catalog pass left unconfirmed words")
    print(f"Bank-first pass finished in {time.perf_counter()-start:.2f}s. "
          + ("Switching solver." if state.fallback_reason else "Checking results."),flush=True)
    return True,progress,latest



