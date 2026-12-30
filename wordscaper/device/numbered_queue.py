"""One pass over a uniquely identified numbered puzzle, independent of tile colors."""
from dataclasses import dataclass, field
import time

from wordscaper.device.bank_first import complete_wheel, exact_catalog_entry
from wordscaper.device.catalog_paths import CatalogPaths
from wordscaper.device.native_ios import PreviewCheck
from wordscaper.vision.level import detect_level
from wordscaper.vision.red_crossword import red_numbered_level, numbered_header_matches, compact_countdown
from wordscaper.vision.wheel import detect_wheel_letters
from wordscaper.vision.red_crossword import red_layout, unfamiliar_catalog_layout, observed_completed_words, scan_red_candidates
from collections import Counter
from .supervisor import Phase, Supervisor
from wordscaper.vision.red_crossword import glyph_lattice, infer_numbered_level
from concurrent.futures import ThreadPoolExecutor

_heading = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Queue heading")


def resume_priority(frame, wheel, answers, cmd, entry=None):
    """Optional cold-start ordering hint. Never remove answers or grant credit."""
    try:
        layout = unfamiliar_catalog_layout(frame) or red_layout(frame, timed=False, tesseract_cmd=cmd)
        if layout is None or not any(t.filled for t in layout.tiles.values()):
            return set()
        if Counter(s.length for s in layout.slots) != Counter(map(len, answers)):
            # A floating control may cover a crossing. Only use surviving
            # patterns to reorder, never to exclude or credit an answer.
            if not entry or not entry.get("level"):
                return set()
            scan = scan_red_candidates(frame, layout, wheel, None, [entry], cmd,
                                       level=entry["level"], require_level=True)
            if len(set(scan.completed) & answers) < 2:
                return set()
            return {c.word for c in scan.primary if c.word in answers
                    and any(ch.isalpha() for ch in c.pattern)}
        lengths = {s.length for s in layout.slots if any(not layout.tiles[c].filled for c in s.cells)}
        if not lengths:
            return set()
        done = observed_completed_words(frame, layout, wheel, cmd)
        return {w for w in answers if len(w) in lengths and w not in done}
    except (ValueError, RuntimeError, OSError):
        return set()


@dataclass
class NumberedQueue:
    level: int | None = None
    reference: object = None
    heading: object = None
    wheel: list = field(default_factory=list)
    paths: CatalogPaths = field(default_factory=CatalogPaths)
    record: object = None
    streak: int = 0
    deferred: bool = False
    misses: int = 0
    preferred: set = field(default_factory=set)
    previous_word: str = ""
    delayed_after: int | None = None
    delayed_count: int = 0

    restoring: bool = False
    countdown: bool = False
    verify_interior: bool = False

    @classmethod
    def recover(cls, control, prior=None):
        """Keep the answer ledger. Never carry paths or frame IDs into a new scan."""
        if (not control or not control.record or control.expected is not None
                or control.opened not in (None, control.level)):
            return cls()
        same = prior is not None and prior.record is control.record
        return cls(level=control.level,record=control.record,restoring=True,
                   previous_word=prior.previous_word if same else "",
                   preferred=set(prior.preferred) if same else set())

    def recheck_delayed(self, obs, entries, opened, cmd, same_surface, control=None):
        """Verify the same physical puzzle independently after a stale preview."""
        ident = obs.frame.info.get("native_frame_id")
        if (not isinstance(ident, int) or (self.delayed_after is not None and ident <= self.delayed_after)
                or opened not in (None, self.level)
                or not self.matches(obs.frame, obs.image, same_surface)):
            return False
        # Independent crops from one immutable frame. Never transfer a
        # recognizer future across gestures or share a wheel OCR cache.
        heading = _heading.submit(red_numbered_level,obs.frame,cmd)
        try:
            wheel = detect_wheel_letters(obs.image, tesseract_cmd=cmd, cache=None,
                                         require_ring=True)
        except ValueError:
            return False
        finally:
            level = heading.result(timeout=5)
        if level != self.level:
            # Timed games can replace the number with a countdown. Only a
            # verified unchanged board may substitute for an absent number.
            if (level is not None or not control or control.record is not self.record
                    or not control.same_board(obs.image,same_surface)):
                return False
        if not wheel or not complete_wheel(wheel, obs.image) or len(wheel) != len(self.wheel):
            return False
        if not all(any(old.letter == g.letter and max(abs(x-y) for x,y in
                   zip(old.center, g.center)) <= 8 for g in wheel) for old in self.wheel):
            return False
        entry = exact_catalog_entry(entries, self.level, wheel)
        return bool(entry and self.record.answers == {w.upper() for w in entry["answers"]})

    def matches(self, frame, image, same_surface):
        return (self.reference is not None
                and same_surface(self.reference, image, self.wheel, None)
                and (compact_countdown(frame) if self.countdown else
                     self.heading is None or numbered_header_matches(self.heading, frame)))

    def identify(self, obs, entries, session, opened, cmd, cache, same_surface):
        if self.deferred:
            return False
        if self.record is not None and opened in (None, self.level) and self.matches(
                obs.frame, obs.image, same_surface):
            return True
        visible = obs.read("queue.heading", lambda: red_numbered_level(obs.frame, cmd))
        if visible is None and (opened is None or self.restoring):
            visible = obs.read("level", lambda: detect_level(obs.image, tesseract_cmd=cmd))
        if self.restoring:
            if opened not in (None,self.level) or visible not in (None,self.level):
                return False
            if visible is None and not session.supervisor.same_board(obs.image,same_surface):
                return False
            opened = self.level
            cache = None
        level = opened or visible
        # A restart loses the verified entrance. The countdown cannot name
        # the level, and several levels can share exactly the same ring.
        layout = None
        if level is None:
            if not compact_countdown(obs.frame):
                return False
            layout = obs.read("queue.glyphs",lambda: glyph_lattice(obs.frame))
            if layout is None:
                return False
        elif session.supervisor and not session.supervisor.permits(level):
            return False
        try:
            wheel = obs.read("wheel.recovery" if self.restoring else "wheel.strict", lambda: detect_wheel_letters(
                obs.image, tesseract_cmd=cmd, cache=cache, require_ring=True))
        except ValueError:
            return False
        if not wheel or not complete_wheel(wheel, obs.image):
            return False
        if layout is not None:
            done = observed_completed_words(obs.frame,layout,wheel,cmd)
            if len(done)<2:
                return False
            letters = "".join(sorted(g.letter for g in wheel))
            level = infer_numbered_level(entries,letters,layout,done)
            if level is None or (session.supervisor and not session.supervisor.permits(level)):
                return False
        entry = exact_catalog_entry(entries, level, wheel)
        if entry is None:
            return False
        if visible and opened and visible != opened:
            # Only a verified opening with an exact live ring can override
            # a noisy heading. Never override two competing valid entries.
            if (exact_catalog_entry(entries, visible, wheel) is not None
                    or not numbered_header_matches(obs.frame, obs.frame)
                    or (self.heading is not None and not numbered_header_matches(
                        self.heading, obs.frame))):
                return False
            print(f"Answer queue: using opened LEVEL {opened} and wheel over OCR {visible}.", flush=True)
        answers = frozenset(w.upper() for w in entry["answers"])
        if layout is not None:
            # Do not accept the near-match branch of infer_numbered_level.
            if (Counter(map(len,answers)) != Counter(s.length for s in layout.slots)
                    or entry.get("tile_count") not in (None,len(layout.tiles))
                    or not done <= answers):
                return False
        if self.restoring and (session.supervisor.wheel != "".join(sorted(g.letter for g in wheel))
                               or answers != self.record.answers):
            return False
        record = session.board(level, (g.letter for g in wheel), answers)
        if record is None or record.answers != answers:
            return False
        control = session.supervisor
        if control and not control.bind(level, wheel, record):
            return False
        if layout is not None:
            self.verify_interior = True
            self.preferred = answers - done
            print(f"Timed resume: LEVEL {level}, {len(done)} visible words, "
                  f"{len(self.preferred)} priority answers.",flush=True)
        elif self.record is not record:
            # A newly opened level always starts directly with the bank.
            # On manual mid-board starts only, push likely solved words back.
            self.preferred = (resume_priority(obs.frame, wheel, answers, cmd, entry)
                              if opened is None and not record.attempts else set())
        self.restoring = False
        self.level, self.record = level, record
        self.wheel, self.reference = list(wheel), obs.image
        # A timer changes every second. Retain its shape, never its digits.
        # The opening and complete catalog wheel are already verified above.
        self.countdown = visible is None and compact_countdown(obs.frame)
        self.heading = (obs.frame if not self.countdown and
                        numbered_header_matches(obs.frame, obs.frame) else None)
        self.streak = 0
        print(f"Answer queue: LEVEL {level}, exact wheel, {len(answers)} answers.", flush=True)
        return True

    def step(self, native, obs, entries, session, opened, cmd, cache, *,
             guard, to_bgr, same_surface, build_path):
        """Return True only after an input. Always route the next frame afresh."""
        if self.delayed_after is not None:
            guard()
            if not self.recheck_delayed(obs, entries, opened, cmd, same_surface):
                self.misses += 1
                if self.misses >= 3:
                    self.deferred = True
                    return False
                time.sleep(.2)
                return None
            self.delayed_after = None
            self.misses = 0
            print("Answer queue: level and wheel reverified after delayed preview.", flush=True)
        recovering = self.restoring
        if not self.identify(obs, entries, session, opened, cmd, cache, same_surface):
            if recovering:
                return False
            # During a fill animation, even the heading can briefly change.
            # Never swipe through it or discard the queue on one such frame.
            if self.record is not None and not self.deferred and self.misses < 2:
                self.misses += 1
                guard()
                time.sleep(.15)
                return None
            return False
        record = self.record
        pending = sorted(record.answers - record.confirmed - record.attempts.keys(),
                         key=lambda w: (w not in self.preferred, -len(w), w))
        control = session.supervisor
        retry = False
        if control and not pending:
            # Limit redundant swipes when preview OCR is unavailable. Leave
            # the third attempt to independently verified physical crossings.
            uncertain = sorted((w for w in record.answers-record.confirmed
                                if record.attempts.get(w)==1 and record.previews.get(w)!="match"),
                               key=lambda w:(record.previews.get(w)!="mismatch",-len(w),w))
            budget = 3-sum(n>1 for n in record.attempts.values())
            if uncertain and budget>0:
                control.enter(Phase.RETRY)
                pending = uncertain[:budget]
                retry = True
                guard()
                # Recovery identification already did an uncached full ring
                # read on this observation. Do not run it twice.
                if not recovering and not self.recheck_delayed(obs, entries, opened, cmd, same_surface, control):
                    self.deferred = True
                    control.enter(Phase.CROSS)
                    return False
        if not pending:
            if control:
                control.enter(Phase.CROSS)
            self.deferred = True
            print("Answer queue finished. Checking results or remaining crossings.", flush=True)
            return False
        word = pending[0]
        self.paths.prepare(self.level, self.wheel, pending, build_path)
        guard()
        # A 3 fps stream can miss a fixed 450 ms deadline during a single
        # delayed conversion. Always require a newer frame before input.
        interval = obs.frame.info.get("native_frame_interval", 0)
        timeout = min(1.5, max(.45, interval*3)) if isinstance(interval, (int,float)) else .45
        before = native.capture_fresh(obs.frame, timeout=timeout)
        current = to_bgr(before) if before is not None else None
        stable = before is not None and self.matches(before,current,same_surface)
        if stable and self.verify_interior:
            stable = Supervisor.stable_interior(self.reference,current)
        if stable and recovering:
            # Require a distinct native frame. An overlay may leave the
            # wheel visible while changing the actual playing surface.
            prior_id = obs.frame.info.get("native_frame_id")
            next_id = before.info.get("native_frame_id")
            stable = (isinstance(prior_id,int) and isinstance(next_id,int)
                      and next_id>prior_id and control.stable_interior(obs.image,current))
        if not stable:
            if recovering:
                self.reference = self.heading = None
                self.restoring = True
            # Never let the caller act on an observation superseded by a
            # failed preflight. Return to navigation without sending input.
            self.misses += 1
            if self.misses >= 3:
                self.deferred = True
            return None
        self.misses = 0
        self.verify_interior = False
        guard()
        print(f"Answer queue L{self.level}: {word} ({len(pending)} left).", flush=True)
        careful = retry or bool(control and control.careful())
        path = self.paths.take(word, self.wheel, build_path)
        started = time.monotonic()
        verdict = native.swipe_points(before, path,
                                      guard=guard, target=word, wheel=self.wheel,
                                      fast=not careful, accelerate=not careful and self.streak >= 2)
        record.sent(word, 2 if retry else 1, verdict)
        check = PreviewCheck(native, word, verdict)
        # Allow the preview to resolve and the wheel to settle. Never wait
        # on the appearance, shape or color of the crossword itself.
        latest = before
        deadline = time.monotonic() + (.85 if len(pending) == 1 else .35)
        while time.monotonic() < deadline:
            guard()
            fresh = native.capture_fresh(latest, timeout=.12)
            if fresh is None:
                break
            latest = fresh
            check.observe(fresh)
            if check.verdict == "mismatch" or (control and check.verdict=="match" and
                                                len(pending)>1 and not careful):
                break
            time.sleep(.025)
        record.previews[word] = check.verdict
        self.streak = self.streak + 1 if check.verdict == "match" else 0
        if control:
            text = getattr(native, "last_preview_text", None)
            delayed = (isinstance(text,str) and len(text)>=2 and
                       self.previous_word.startswith(text) and not word.startswith(text))
            control.sent(word, check.verdict, path, time.monotonic()-started, delayed)
            if check.verdict=="mismatch":
                control.failure("preview mismatch",latest,target=word,delayed=delayed,
                                previous_word=self.previous_word)
            if check.verdict=="mismatch":
                # Both stale previews and actual errors require live evidence
                # before continuing. Never infer acceptance from a prefix.
                self.delayed_after = latest.info.get("native_frame_id")
                if not isinstance(self.delayed_after,int):
                    self.deferred = True
        elif check.verdict == "mismatch":
            text = getattr(native, "last_preview_text", None)
            ident = latest.info.get("native_frame_id")
            if (isinstance(text, str) and len(text) >= 3 and self.previous_word.startswith(text)
                    and not word.startswith(text) and isinstance(ident, int)
                    and len(pending) > 1 and self.delayed_count < 2):
                # A previous selection can still be arriving after release.
                # Keep this attempt unconfirmed. Require a new frame, heading,
                # complete ring and normal fresh preflight before continuing.
                self.delayed_after = ident
                self.delayed_count += 1
                print("Answer queue: previous word still visible, waiting to reverify.", flush=True)
            else:
                self.deferred = True
                print("Answer queue: preview mismatch, rechecking the board.", flush=True)
        self.previous_word = word
        return True
