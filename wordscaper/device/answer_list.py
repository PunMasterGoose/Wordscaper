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
from wordscaper.vision.preview import SelectionPreview
from wordscaper.solver.answer_bank import entries_for_wheel, entries_for_level
from wordscaper.vision.wheel import read_key_slots
from wordscaper.vision.red_crossword import compact_countdown, red_numbered_level


@dataclass
class Checklist:
    answers: tuple
    pending: deque = field(init=False)
    retries: set[str] = field(default_factory=set,init=False)
    suspect: set[str] = field(default_factory=set,init=False)
    last_attempt: str | None = field(default=None,init=False)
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

    def submitted(self, interval=0):
        # Successful lift is an attempt, never evidence of a match.
        if self.careful:
            raise ValueError("Recovery needs an exact preview")
        self.last_attempt = self.pending.popleft()
        if isinstance(interval,(int,float)) and interval>=.10:
            self.suspect.add(self.last_attempt)

    def disturbed(self):
        if self.last_attempt is not None:
            self.suspect.add(self.last_attempt)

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
        # Prioritize interrupted or low-FPS contacts without removing any
        # answers. Only the game advancing can end the recovery pass early.
        self.pending.extend(sorted(self.answers,key=lambda w:w not in self.suspect))
        self.suspect.clear()
        self.last_attempt = None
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


def submit(native,fresh,path,wheel,word,slow,guard,*,word_drop=False):
    if slow:
        minimum,segment,start,waypoint = .45,.23,.24,.11
    elif word_drop:
        minimum,segment,start,waypoint = .45,.15,.16,.04
    else:
        minimum,segment,start,waypoint = .30,.105,.12,.02
    return native.swipe_points(fresh,path,guard=guard,target=word,wheel=wheel,
        require_preview=slow or word_drop,key_pass=not (slow or word_drop),
        word_drop=word_drop,duration=max(minimum,(len(path)-1)*segment),
        start_hold=start,waypoint_hold=waypoint)


def play(native,args,stop,keys,entries,*,lexicon=None):
    if not entries:
        raise ValueError("Answer-list play needs an answer bank.")
    cmd = args.tesseract_cmd
    control = getattr(args,"_control",None)
    session = Session(supervisor=control)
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
    def guard():
        keys.guard(stop)
    if active and control:
        control.enter(Phase.SCAN)
    print("Answer list ready. F12 starts/pauses. Esc exits.",flush=True)
    while not stop.is_set():
        try:
            if not active:
                if not keys.wait_to_start(stop):
                    break
                active = True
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
                queue.disturbed()
                later = native.capture_fresh(frame,timeout=.25)
                guard()
                if later is not None and later.info.get("native_frame_id",-1)>frame.info.get("native_frame_id",-1):
                    frame = later
                    image = ui.pil_to_bgr(frame)
                    on_wheel = ui._same_play_surface(reference,image,wheel,None)
            if on_wheel and (queue.pending or ui.detect_circled_close(frame) is None):
                exhausted = not queue.pending
                if not queue.ready(frame,time.monotonic()):
                    time.sleep(.15)
                    continue
                if exhausted:
                    # The same idle ring has been visible for ten seconds.
                    # Re-read it directly, falling back to full routing on doubt.
                    found = identify(frame,image,entries,level,control,cmd)
                    if not found or found[0]!=level or found[2]!=queue.answers:
                        reference = None
                        continue
                    wheel = found[1]
                    paths = {word:ui.build_wheel_path(word,wheel) for word in queue.answers}
                    reference = image
                    if control:
                        control.list_pending = set(queue.pending)
                    continue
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
                # A lingering selection can hide strokes in the next
                # baseline. Wait for it to clear before starting a drag.
                previous = getattr(native,"released_selection",None)
                if queue.careful and isinstance(previous,SelectionPreview) and previous.read(fresh)==previous.target:
                    time.sleep(.06)
                    continue
                guard()
                slow = queue.careful
                started = time.monotonic()
                verdict = submit(native,fresh,path,wheel,word,slow,guard)
                sent = not slow and verdict=="submitted"
                if sent:
                    queue.submitted(fresh.info.get("native_frame_interval",0))
                else:
                    queue.finish(verdict)
                record.sent(word,record.attempts.get(word,0)+1,verdict)
                if control:
                    control.list_pending = set(queue.pending)
                    control.sent(word,verdict,path,time.monotonic()-started,False)
                if sent or verdict=="match":
                    # A swipe on the revalidated wheel separates popup visits.
                    # Identical offers can return many levels later.
                    popup.reset()
                    count += 1
                    status = "submitted" if sent else "verified"
                    print(f"Key {level} {status} {word}. {len(queue.pending)} left.",flush=True)
                    if args.max_words and count>=args.max_words:
                        active = False
                else:
                    print(f"Keeping {word} pending. Retrying at careful speed.",flush=True)
                check_return = bool(queue.pending)
                settle_until = time.monotonic()+.85 if check_return else 0.0
                time.sleep(.08 if sent and queue.pending else .12 if verdict=="match" and queue.pending else .42 if slow else .30)
                continue

            # Only handle navigation when the wheel is absent or changed.
            if queue is not None:
                queue.baseline = None
            if (ui.detect_star_rush_timeout(frame,cmd) is not None or
                    (ui.prize_dash_panel(frame) is not None and ui.detect_prize_dash(frame,cmd) is not None)
                    or ui.detect_circled_close(frame) is not None):
                cleared = ui.clear_popups(native,frame,guard=guard,tesseract_cmd=cmd,retry_state=popup)
                if cleared is not frame:
                    continue
                time.sleep(.35)
                continue
            # Some runs replace the next numbered button with a mandatory
            # bonus. Check its two labels before ordinary home/result OCR.
            counter,entrance = ui.special_screen_hints(frame)
            if entrance:
                target = ui.word_drop_entry(frame,cmd)
                if target is not None:
                    if time.monotonic()-bonus.tapped_at>=4 and ui.open_word_drop(
                            native,frame,target,guard=guard,tesseract_cmd=cmd):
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
                        bonus.step(native,frame,image,left,lexicon,entries,cmd,guard)
                    elif not left:
                        ui.clear_popups(native,frame,guard=guard,tesseract_cmd=cmd,retry_state=popup)
                    time.sleep(.4)
                    continue
            button = ui.detect_level_button(image,tesseract_cmd=cmd)
            if button:
                if control and not control.permits(button.level):
                    time.sleep(.4)
                    continue
                _,opened = ui.open_level_if_visible(native,frame,guard=guard,button=button,tesseract_cmd=cmd)
                if opened:
                    if control:
                        control.opening(opened)
                    hint,reference = opened,None
                    bonus = BonusList()
                continue
            finished = ui.completion_level(frame,cmd)
            if finished is not None and (finished == (level or hint) or (level is None and hint is None)):
                if control:
                    control.clear(finished)
                hint = finished+1
                queue = reference = level = None
                ui.skip_completion(native,finished,guard=guard,tesseract_cmd=cmd,popup_retry=popup,perpetual=True)
                continue
            if bonus.active:
                # A transient counter miss must not start numbered play.
                ui.clear_popups(native,frame,guard=guard,tesseract_cmd=cmd,retry_state=popup)
                time.sleep(.4)
                continue
            # Never launch wheel OCR or generic popup OCR on an obsolete
            # animation if the original wheel has since returned.
            if reference is not None and queue.pending:
                later = native.capture_fresh(frame,timeout=.25)
                guard()
                if later is not None and later.info.get("native_frame_id",-1)>frame.info.get("native_frame_id",-1):
                    latest = ui.pil_to_bgr(later)
                    if ui._same_play_surface(reference,latest,wheel,None):
                        continue
            found = identify(frame,image,entries,hint,control,cmd)
            if not found:
                ui.clear_popups(native,frame,guard=guard,tesseract_cmd=cmd,retry_state=popup)
                time.sleep(.45)
                continue
            number,ring,words = found
            paths = {word:ui.build_wheel_path(word,ring) for word in words}
            record = session.board(number,(g.letter for g in ring),words)
            if control and not control.bind(number,ring,record):
                continue
            if queue is None or number!=level or queue.answers!=words:
                queue = Checklist(words)
                print(f"LEVEL {number} | {len(words)} answers | fast pass, verified recovery",flush=True)
            if control:
                control.list_pending = set(queue.pending)
                control.enter(Phase.BANK)
            hint = level = number
            wheel,reference = ring,image
            check_return = False
        except PauseRequested:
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
    args._perpetual_active = False
