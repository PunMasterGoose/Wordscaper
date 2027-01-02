"""Answer-key-only native play. No grid detection or fill verification."""
from collections import deque
from dataclasses import dataclass, field
import sqlite3
import time

import numpy as np

from . import runner as ui
from .bank_first import complete_wheel, exact_catalog_entry
from .native_ios import PauseRequested, StopRequested
from .reliability import Session
from .supervisor import Phase
from wordscaper.solver.answer_bank import entries_for_wheel, entries_for_level
from wordscaper.vision.wheel import read_key_slots
from wordscaper.vision.red_crossword import compact_countdown, red_numbered_level


@dataclass
class KeyLoop:
    """Repeat a numbered key in catalog order until the surface changes."""
    answers: tuple
    pending: deque = field(init=False)
    replay_at: float = 0.0
    passes: int = 0

    def __post_init__(self):
        self.pending = deque(self.answers)

    def submitted(self, now):
        self.pending.popleft()
        if not self.pending:
            self.replay_at = now + 5.0
            self.passes += 1

    def ready(self, now):
        if not self.pending and now >= self.replay_at:
            self.pending.extend(self.answers)
        return bool(self.pending)


@dataclass
class Checklist:
    """Word Drop has no numbered key and still uses its own preview."""
    answers: tuple
    pending: deque = field(init=False)
    retries: set[str] = field(default_factory=set,init=False)
    quiet_since: float | None = None
    baseline: object = None

    def __post_init__(self):
        self.pending = deque(self.answers)

    @property
    def careful(self):
        return bool(self.pending and self.pending[0] in self.retries)

    def finish(self, verdict):
        if verdict == "match":
            self.pending.popleft()
        else:
            self.retries.add(self.pending[0])
            self.pending.rotate(-1)

    def ready(self, frame, now):
        if self.pending:
            return True
        # Ignore countdown ticks and small incidental animation. Compare
        # against the start of the quiet interval, not just the last frame.
        w,h = frame.size
        view = np.asarray(frame.crop((0,int(.13*h),w,int(.88*h))).resize((54,90)).convert("L"),
                          dtype=np.int16)
        if self.baseline is None or (np.abs(view-self.baseline)>30).mean()>.025:
            self.quiet_since,self.baseline = now,view
            return False
        if now-self.quiet_since < 10:
            return False
        self.pending.extend(self.answers)
        self.quiet_since = self.baseline = None
        self.retries.update(self.answers)
        print("Same screen for 10 seconds. Replaying the full key carefully.",flush=True)
        return True


def recent_level(control, letters):
    """A recent uninterrupted board is a hint only, never a saved path."""
    if not control:
        return None
    path = control.history.directory/"levels.sqlite3"
    if not path.is_file():
        return None
    try:
        db = sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=.2)
        try:
            row = db.execute("SELECT level,wheel,kind,stamp FROM events WHERE kind IN "
                             "('board','clear') ORDER BY rowid DESC LIMIT 1").fetchone()
        finally:
            db.close()
    except sqlite3.Error:
        return None
    if row and row[1]==letters and row[2]=="board" and 0<=time.time()-row[3]<86400:
        return row[0]


@dataclass
class NavigationHealth:
    slow_since: float | None = None
    samples: int = 0
    popup_at: float = 0

    def observe(self, args, interval, now, idle):
        # The transport already publishes a rolling median. Only sample
        # outside active play, never reconnect for a single slow frame.
        if not interval or interval < .2:
            self.slow_since = None
            self.samples = 0
            self.popup_at = 0
            return
        if self.slow_since is None or now-self.slow_since > idle:
            self.samples = 0
            self.slow_since = now
        self.samples += 1
        if (not args.max_words and idle>=30 and self.samples>=3 and
                now-self.slow_since>=20 and now>=getattr(args,"_refresh_after",0)):
            args._refresh_after = now+180
            raise ui.NativeConnectionLost("Sustained slow video during idle navigation. Refreshing stream")

    def allow_popup(self, now):
        if self.slow_since is None:
            return True
        if now < self.popup_at:
            return False
        self.popup_at = now+5
        return True


class EntranceRetry(ui.LevelOpenRetry):
    """Keep a verified target across slow transitions without pausing play."""
    def reset(self):
        super().reset()
        self.retry_at = 0.0

    def failed(self, frame, point, options):
        # Called only after a reconfirmed tap and the transition deadline.
        self.failures += 1
        if self.failures >= 3:
            self.retry_at = time.monotonic()+30
            print(f"LEVEL {self.level} still unconfirmed. Checking for a late board before retrying.",flush=True)

    def waiting(self, number, now):
        if self.level != number or not self.retry_at:
            return False
        if now < self.retry_at:
            return True
        self.reset()
        return False


def quick_board(frame,image,entries,hint,control,cmd):
    """Skip home/result OCR only for an exact physical ring at a known level."""
    if not hint or (control and not control.permits(hint)):
        return None
    sizes = {len(row["wheel"]) for row in entries_for_level(entries,hint) if row.get("wheel")}
    if len(sizes)!=1:
        return None
    try:
        ring = read_key_slots(image,sizes.pop(),cmd)
    except ValueError:
        return None
    if not ring or not complete_wheel(ring,image):
        return None
    entry = exact_catalog_entry(entries,hint,ring)
    if not entry:
        return None
    visible = None if compact_countdown(frame) else red_numbered_level(frame,cmd)
    if visible and visible!=hint:
        return None
    return hint,ring,tuple(dict.fromkeys(word.upper() for word in entry["answers"]))


def identify(frame,image,entries,hint,control,cmd):
    timed = compact_countdown(frame)
    visible = None if timed else red_numbered_level(frame,cmd)
    if visible is None and not timed and hint is None:
        visible = ui.detect_level(image,tesseract_cmd=cmd)
    if visible and hint and visible!=hint:
        return None
    level = visible or hint
    if not level and not timed:
        return None
    try:
        sizes = {len(row["wheel"]) for row in entries_for_level(entries,level)} if level else set()
        wheel = read_key_slots(image,sizes.pop(),cmd) if len(sizes)==1 else []
        if not wheel or not complete_wheel(wheel,image) or not exact_catalog_entry(entries,level,wheel):
            wheel = ui.detect_wheel_letters(image,tesseract_cmd=cmd,require_ring=True)
    except ValueError:
        return None
    if not wheel or not complete_wheel(wheel,image):
        return None
    letters = "".join(sorted(g.letter for g in wheel))
    if not level:
        levels = {row["level"] for row in entries_for_wheel(entries,letters) if row.get("level")}
        level = next(iter(levels)) if len(levels)==1 else recent_level(control,letters)
        if not level:
            print(f"Ambiguous wheel {letters}. Open the level from home or launch with --level NUMBER.",flush=True)
            return None
    entry = exact_catalog_entry(entries,level,wheel)
    if not entry or (control and not control.permits(level)):
        return None
    return level,wheel,tuple(dict.fromkeys(word.upper() for word in entry["answers"]))


@dataclass
class BonusList:
    """Word Drop has a live counter and a changing ring, no numbered key."""
    active: bool = False
    tapped_at: float = -float("inf")
    letters: str = ""
    remaining: int | None = None
    queue: Checklist | None = None
    reference: object = None
    wheel: list = field(default_factory=list)

    def step(self,native,frame,image,remaining,lexicon,entries,cmd,guard):
        self.active = True
        if self.reference is not None and ui._same_play_surface(self.reference,image,self.wheel,None):
            wheel = self.wheel
        else:
            wheel = ui.read_drop_wheel(frame,cmd)
            if not wheel:
                wheel = ui.detect_wheel_letters(image,tesseract_cmd=cmd,require_ring=True)
            if not ui.valid_drop_wheel(wheel,frame):
                return
            self.reference,self.wheel = image,wheel
        letters = "".join(sorted(g.letter for g in wheel))
        if self.queue is None or self.letters!=letters or remaining>self.remaining:
            words = ui.drop_candidates(lexicon,letters,ui.catalog_frequencies(entries),set())
            if not words:
                return
            self.queue = Checklist(tuple(words))
            self.letters = letters
        self.remaining = remaining
        if not self.queue.ready(frame,time.monotonic()):
            return
        word = self.queue.pending[0]
        path = ui.build_wheel_path(word,wheel)
        guard()
        fresh = native.capture_fresh(frame,timeout=.8)
        if (fresh is None or fresh.info.get("native_frame_id",-1)<=frame.info.get("native_frame_id",-1)
                or not ui._same_play_surface(image,ui.pil_to_bgr(fresh),wheel,None)
                or ui.word_drop_count(fresh,cmd)!=remaining or ui.detect_circled_close(fresh) is not None):
            return
        guard()
        print(f"Word Drop | {remaining} left | trying {word}",flush=True)
        self.queue.finish(submit(native,fresh,path,wheel,word,self.queue.careful,guard,word_drop=True))
        return True


def submit(native,fresh,path,wheel,word,slow,guard,*,word_drop=False):
    if word_drop and slow:
        minimum,segment,start,waypoint = .45,.23,.24,.11
    elif word_drop:
        minimum,segment,start,waypoint = .45,.15,.16,.04
    else:
        minimum,segment,start,waypoint = .30,.105,.12,.02
    return native.swipe_points(fresh,path,guard=guard,target=word,wheel=wheel,
        require_preview=word_drop,key_pass=not word_drop,
        word_drop=word_drop,duration=max(minimum,(len(path)-1)*segment),
        start_hold=start,waypoint_hold=waypoint)


def _resume_ready(native,stop,keys,entries,hint,control,cmd):
    """Passive reconnect gate. Never reuse a frame or gesture from the old stream."""
    from wordscaper.vision.startup import game_screen_ready
    print("Reconnected. Waiting for Wordscapes before resuming.",flush=True)
    while not stop.is_set():
        keys.guard(stop)
        frame = native.capture()
        try:
            ready = game_screen_ready(frame,cmd)
            if not ready and hint:
                ready = quick_board(frame,ui.pil_to_bgr(frame),entries,hint,control,cmd)
        except ValueError:
            ready = None
        except RuntimeError as exc:
            if type(exc) is not RuntimeError or str(exc)!="Tesseract process timeout":
                raise
            ready = None
        keys.guard(stop)
        if ready:
            print("Wordscapes verified. Resuming from a fresh scan.",flush=True)
            return
        stop.wait(1)
    raise StopRequested


def play(native,args,stop,keys,entries,*,lexicon=None):
    if not entries:
        raise ValueError("Answer-list play needs an answer bank.")
    cmd = args.tesseract_cmd
    control = getattr(args,"_control",None)
    session = Session(supervisor=control)
    health = NavigationHealth()
    retry = EntranceRetry()
    popup = ui.PopupRetryState()
    bonus = BonusList()
    hint = getattr(args,"level",None)
    if control:
        hint = control.opened or control.expected or control.level or hint
    active = getattr(args,"_perpetual_active",False)
    startup = getattr(args,"startup",None)
    active = active or bool(startup and startup.consume_start())
    queue = reference = None
    settle_until = 0.0
    check_return = False
    level = None
    count = 0
    last_activity = time.monotonic()
    stalled = False
    recovery_at = 60

    def activity():
        nonlocal last_activity,stalled,recovery_at
        recovery_at = 60
        last_activity = time.monotonic()
        if stalled and control:
            control.progress()
        stalled = False

    def guard():
        keys.guard(stop)

    def finish_level(finished):
        nonlocal hint,queue,reference,level
        if control:
            control.clear(finished)
        activity()
        hint = finished+1
        queue = reference = level = None
        ui.skip_completion(native,finished,guard=guard,tesseract_cmd=cmd,popup_retry=popup,perpetual=True)

    if active and getattr(args,"_verify_resume",False):
        if control:
            control.enter(Phase.WATCH)
        try:
            _resume_ready(native,stop,keys,entries,hint,control,cmd)
        except PauseRequested:
            active = args._perpetual_active = False
            if control:
                control.enter(Phase.PAUSED)
            print("Paused during verification. F12 resumes.",flush=True)
        except StopRequested:
            if keys.stopped():
                args._perpetual_active = False
            return
        args._verify_resume = False
        activity()
    if active and control:
        control.enter(Phase.SCAN)
    print("Answer list ready. F12 starts/pauses. Esc exits.",flush=True)
    while not stop.is_set():
        try:
            if not active:
                if not keys.wait_to_start(stop):
                    break
                active = True
                activity()
                count = 0
                if control:
                    control.enter(Phase.SCAN)
                print("Playing. Scanning Wordscapes now. F12 pauses.",flush=True)
            args._perpetual_active = args.max_words==0
            guard()
            frame = native.capture()
            image = ui.pil_to_bgr(frame)
            if control:
                control.tick(frame)
            now = time.monotonic()
            idle = now-last_activity
            independent_scan = stalled and idle>=recovery_at
            if not stalled and idle>=30:
                stalled = True
                reference = None
                check_return = False
                if control:
                    control.escalate(30)
                print("Idle for 30 seconds. Rescanning for a verified board or home screen.",flush=True)
            elif independent_scan:
                if control:
                    control.escalate(recovery_at)
                recovery_at += 30
                popup = ui.PopupRetryState()
                reference = None
                check_return = False
                print("Still idle. Resetting popup checks and rechecking level identity.",flush=True)
            on_wheel = reference is not None and ui._same_play_surface(reference,image,wheel,None)
            # Let a released wheel return to idle before running expensive
            # navigation OCR. Never swipe during an uncertain transition.
            if not on_wheel and reference is not None and check_return:
                if time.monotonic()<settle_until:
                    time.sleep(.05)
                    continue
                # A delayed capture can consume the entire settle window.
                # Check one later frame before paying for a navigation scan.
                check_return = False
                later = native.capture_fresh(frame,timeout=.25)
                guard()
                if later is not None and later.info.get("native_frame_id",-1)>frame.info.get("native_frame_id",-1):
                    frame = later
                    image = ui.pil_to_bgr(frame)
                    on_wheel = ui._same_play_surface(reference,image,wheel,None)
            if on_wheel and (queue.pending or ui.detect_circled_close(frame) is None):
                if not queue.pending:
                    now = time.monotonic()
                    if not queue.ready(now):
                        time.sleep(min(.15,queue.replay_at-now))
                        continue
                    print(f"Key {level} still open. Starting pass {queue.passes+1}.",flush=True)
                    if control:
                        control.list_pending = set(queue.pending)
                word = queue.pending[0]
                path = paths[word]
                fresh = native.capture_fresh(frame,timeout=.8)
                if (fresh is None or fresh.info.get("native_frame_id",-1)<=frame.info.get("native_frame_id",-1)
                        or not ui._same_play_surface(reference,ui.pil_to_bgr(fresh),wheel,None)):
                    continue
                # Run the close scan once, on the newer frame. Route a
                # positive to popup handling even if the wheel is visible.
                if ui.detect_circled_close(fresh) is not None:
                    reference = None
                    continue
                guard()
                started = time.monotonic()
                submit(native,fresh,path,wheel,word,False,guard)
                released = time.monotonic()
                activity()
                # A completed gesture is an attempt. Never infer a fill.
                verdict = "resubmitted" if queue.passes else "submitted"
                queue.submitted(released)
                record.sent(word,record.attempts.get(word,0)+1,verdict)
                if control:
                    control.list_pending = set(queue.pending)
                    control.sent(word,verdict,path,released-started,False)
                popup.reset()
                count += 1
                print(f"Key {level} {verdict} {word}. {len(queue.pending)} left.",flush=True)
                if args.max_words and count>=args.max_words:
                    active = False
                check_return = bool(queue.pending)
                settle_until = released+.85 if check_return else 0.0
                time.sleep(.08 if check_return else .30)
                continue

            # Only handle navigation when the wheel is absent or changed.
            health.observe(args,frame.info.get("native_frame_interval"),now,idle)
            if (ui.detect_star_rush_timeout(frame,cmd) is not None or
                    (ui.prize_dash_panel(frame) is not None and ui.detect_prize_dash(frame,cmd) is not None)
                    or ui.detect_circled_close(frame) is not None):
                cleared = ui.clear_popups(native,frame,guard=guard,tesseract_cmd=cmd,retry_state=popup)
                if cleared is not frame:
                    continue
                time.sleep(.35)
                continue
            # Results can disappear before home/bonus OCR finishes. Check
            # once on a changed surface after the last word, behind modals.
            checked_results = (queue is not None and not queue.pending and
                               level is not None and not bonus.active)
            if checked_results and ui.completion_level(frame,cmd)==level:
                finish_level(level)
                continue
            # Some runs replace the next numbered button with a mandatory
            # bonus. Check its two labels before ordinary home/result OCR.
            counter,entrance = ui.special_screen_hints(frame)
            if entrance:
                target = ui.word_drop_entry(frame,cmd)
                if target is not None:
                    if time.monotonic()-bonus.tapped_at>=4 and ui.open_word_drop(
                            native,frame,target,guard=guard,tesseract_cmd=cmd):
                        activity()
                        bonus = BonusList(active=True,tapped_at=time.monotonic())
                        reference = None
                        if control:
                            control.enter(Phase.SPECIAL)
                    time.sleep(.4)
                    continue
            if bonus.active or counter:
                left = ui.word_drop_count(frame,cmd)
                if left is not None:
                    reference = None
                    if left and lexicon is not None:
                        if bonus.step(native,frame,image,left,lexicon,entries,cmd,guard):
                            activity()
                    elif not left:
                        ui.clear_popups(native,frame,guard=guard,tesseract_cmd=cmd,retry_state=popup)
                    time.sleep(.4)
                    continue
            found = None if bonus.active or counter else quick_board(frame,image,entries,hint,control,cmd)
            button = None if found else ui.detect_level_button(image,tesseract_cmd=cmd)
            if button:
                conflict = bool(control and not control.permits(button.level))
                if conflict and (not stalled or not entries_for_level(entries,button.level)):
                    time.sleep(.4)
                    continue
                if retry.retry_at and retry.waiting(button.level,time.monotonic()):
                    time.sleep(.4)
                    continue
                rows = entries_for_level(entries,button.level)
                slots = len(rows[0].get("wheel","")) if len(rows)==1 else None
                try:
                    _,opened = ui.open_level_if_visible(native,frame,guard=guard,button=button,
                        tesseract_cmd=cmd,resync_home=conflict,retry_state=retry,slot_count=slots)
                except ValueError:
                    if retry.level==button.level and retry.failures and not conflict:
                        hint = retry.level
                        bonus = BonusList()
                    raise
                if opened:
                    if conflict:
                        control.resync_home(opened)
                        session = Session(supervisor=control)
                        queue = level = None
                    elif control:
                        control.opening(opened)
                    activity()
                    hint,reference = opened,None
                    bonus = BonusList()
                elif conflict:
                    time.sleep(.2)
                continue
            if not found and not checked_results:
                finished = ui.completion_level(frame,cmd)
                if finished is not None and (finished == (level or hint) or (level is None and hint is None)):
                    finish_level(finished)
                    continue
            if bonus.active:
                # A transient counter miss must not start numbered play.
                ui.clear_popups(native,frame,guard=guard,tesseract_cmd=cmd,retry_state=popup)
                time.sleep(.4)
                continue
            # Never launch wheel OCR or generic popup OCR on an obsolete
            # animation if the original wheel has since returned.
            if not found and reference is not None and queue.pending:
                later = native.capture_fresh(frame,timeout=.25)
                guard()
                if later is not None and later.info.get("native_frame_id",-1)>frame.info.get("native_frame_id",-1):
                    latest = ui.pil_to_bgr(later)
                    if ui._same_play_surface(reference,latest,wheel,None):
                        continue
            if not found:
                found = identify(frame,image,entries,hint,control,cmd)
            if not found and independent_scan and hint:
                # A stale hint may obscure a visible number. Keep the
                # supervisor and exact catalog checks in the independent scan.
                found = identify(frame,image,entries,None,control,cmd)
            if not found:
                if health.allow_popup(now):
                    ui.clear_popups(native,frame,guard=guard,tesseract_cmd=cmd,retry_state=popup)
                time.sleep(.45)
                continue
            number,ring,words = found
            paths = {word:ui.build_wheel_path(word,ring) for word in words}
            record = session.board(number,(g.letter for g in ring),words)
            if control and not control.bind(number,ring,record):
                continue
            retry.reset()
            if queue is None or number!=level or queue.answers!=words:
                activity()
                queue = KeyLoop(words)
                print(f"LEVEL {number} | {len(words)} answers | coordinate swipes, 5s replay",flush=True)
            if control:
                control.list_pending = set(queue.pending)
                control.enter(Phase.BANK)
            hint = level = number
            wheel,reference = ring,image
            check_return = False
        except RuntimeError as exc:
            if type(exc) is not RuntimeError or str(exc)!="Tesseract process timeout":
                raise
            import traceback
            recording = getattr(args,"_launch_recording",None)
            if recording is not None:
                recording.recorder.event("ocr_timeout",level=hint,traceback=traceback.format_exc())
            print("OCR timed out. Retrying on a fresh frame.",flush=True)
            reference = None
            check_return = False
            time.sleep(.5)
        except PauseRequested:
            health = NavigationHealth()
            retry.reset()
            active = args._perpetual_active = False
            reference = None
            if control:
                control.enter(Phase.PAUSED)
            print("Paused. F12 resumes.",flush=True)
        except StopRequested:
            break
        except ValueError as exc:
            print(f"Answer list waiting: {exc}",flush=True)
            reference = None
            time.sleep(.45)
    # stop belongs to the video session. Its teardown also stops the
    # worker, but only user input should cancel perpetual play intent.
    if not stop.is_set() or keys.stopped() or not active or args.max_words:
        args._perpetual_active = False
