"""Perpetual session policy. Saved history can slow input, never authorize it."""
from collections import deque
from enum import Enum
from html import escape
import json
import os
from pathlib import Path
from queue import Queue, Full
import sqlite3
import threading
import time


class Phase(str, Enum):
    PAUSED = "Paused"
    SCAN = "Inspecting screen"
    NAV = "Navigation"
    BANK = "Submitting answers"
    RETRY = "Checking uncertain answers"
    CROSS = "Checking crossings"
    SPECIAL = "Word Drop"
    RECOVER = "Recovering"
    WATCH = "Monitoring without input"
    STOP = "Stopped"


class RunReport:
    """One optional, bounded text report. No images or raw console output."""
    def __init__(self):
        destination = os.environ.get("WORDSCAPER_REPORT_DIR")
        self.folder = Path(destination) if destination else None
        self.events = deque(maxlen=100)
        self.next_write = 0
        self.warned = False

    def update(self,stamp,level,kind,payload,metrics):
        if not self.folder:
            return
        if kind in ("stall","recovered","clear","reconnect","board","mismatch","submission","confirmed"):
            detail = ""
            if kind in ("stall","recovered","reconnect"):
                detail = str(payload)
            elif kind in ("submission","mismatch"):
                detail = str(payload.get("word",""))+" "+str(payload.get("preview",""))
            self.events.append(f"{time.strftime('%H:%M:%S',time.localtime(stamp))} L{level} {kind} {detail}")
        if not metrics or (stamp < self.next_write and kind!="stall" and payload!="Stopped"):
            return
        self.next_write = stamp+30
        try:
            path = self.folder/"Wordscaper-latest.txt"
            temp = path.with_suffix(f".{os.getpid()}.tmp")
            lines = [time.ctime(stamp)] + [f"{k}  {v}" for k,v in metrics.items()]
            temp.write_text("\n".join(lines+[""]+list(self.events)),encoding="utf-8")
            temp.replace(path)
        except OSError as exc:
            if not self.warned:
                print(f"Report folder unavailable ({exc}). Continuing locally.",flush=True)
                self.warned = True


class History:
    """Single bounded writer. Device operations never wait on the dashboard."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.jobs = Queue(256)
        self.slow = set()
        self.dropped = 0
        self.worker = threading.Thread(target=self.write, daemon=True, name="Wordscaper history")
        self.worker.start()

    def put(self, row):
        try:
            self.jobs.put_nowait(row)
        except Full:
            self.dropped += 1

    def close(self):
        if self.worker.is_alive():
            try:
                self.jobs.put(None, timeout=2)
            except Full:
                return
            self.worker.join(3)

    def write(self):
        db = None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            db = sqlite3.connect(self.directory/"levels.sqlite3", timeout=1)
            db.execute("""CREATE TABLE IF NOT EXISTS events(
                run TEXT, stamp REAL, level INTEGER, wheel TEXT, kind TEXT, detail TEXT)""")
            db.execute("CREATE INDEX IF NOT EXISTS lookup ON events(level,wheel,kind)")
            self.slow = set(db.execute("""SELECT level,wheel FROM events WHERE kind='mismatch'
                                        GROUP BY level,wheel HAVING count(*)>=2"""))
            report = RunReport()
            target = self.directory/"live.html"
            temp = target.with_suffix(f".{os.getpid()}.tmp")
            while (item := self.jobs.get()) is not None:
                run, stamp, level, wheel, kind, payload, metrics = item
                report.update(stamp,level,kind,payload,metrics)
                try:
                    if kind:
                        with db:
                            db.execute("INSERT INTO events VALUES(?,?,?,?,?,?)",
                                       (run,stamp,level,wheel,kind,json.dumps(payload,default=str)))
                    if metrics:
                        rows = "".join(f"<tr><th>{escape(k)}</th><td>{escape(str(v))}</td></tr>"
                                       for k,v in metrics.items())
                        temp.write_text('<!doctype html><meta charset="utf-8">'
                            '<meta http-equiv="refresh" content="2"><title>Wordscaper Live</title>'
                            '<style>body{background:#101d2a;color:white;font:18px system-ui;'
                            'margin:5% auto;max-width:780px}th,td{text-align:left;padding:9px;'
                            'border-bottom:1px solid #345}th{color:#8ee3dc;width:230px}</style>'
                            '<h1>Wordscaper Live</h1><table>'+rows+'</table>',encoding="utf-8")
                        temp.replace(target)
                except (OSError,sqlite3.Error) as exc:
                    self.dropped += 1
                    if self.dropped == 1:
                        print(f"History write failed ({exc}). Play continues.",flush=True)
        except (OSError,sqlite3.Error) as exc:
            print(f"Local history unavailable ({exc}). Play continues.",flush=True)
        finally:
            if db:
                db.close()


class Supervisor:
    def __init__(self, history, clock=time.monotonic):
        self.history, self.clock = history, clock
        self.failures = None
        self.run = str(time.time_ns())
        self.start = self.activity = self.board_start = clock()
        self.last_display = -100
        self.sample_start = self.start
        self.cpu_start = time.process_time()
        self.sample_inputs = self.sample_replays = 0
        self.performance = {}
        self.level = self.expected = self.opened = self.record = None
        self.surface = None
        self.wheel = ""
        self.phase = Phase.PAUSED
        self.cleared = set()
        self.health = deque(maxlen=6)
        self.fps = self.inputs = self.matches = self.pauses = 0
        self.recoveries = self.recovered = self.stage = 0
        self.wakes = set()
        self.launch = False
        self.enter(Phase.PAUSED)

    def failure(self, reason, frame=None, **details):
        if self.failures is None:
            return
        try:
            from wordscaper.vision.navigation_diagnostics import failure_timings
            details["navigation"] = failure_timings()
            self.failures.submit(reason,self,frame,details)
        except Exception as exc:
            print(f"Failure report unavailable ({type(exc).__name__}).",flush=True)

    def log(self, kind="", payload=None):
        if self.failures is not None:
            self.failures.note(self.level,kind,payload)
        now = self.clock()
        metrics = None
        if now-self.last_display >= 1 or kind in ("state","clear","stall"):
            self.last_display = now
            window = now-self.sample_start
            if window>=60:
                cpu = time.process_time()
                self.performance = {
                    "Swipes/min": round(60*(self.inputs-self.sample_inputs)/window,1),
                    "Recovery swipes/min": round(60*self.sample_replays/window,1),
                    "Bot CPU cores": round((cpu-self.cpu_start)/window,2),
                }
                print(f"Performance over {window:.0f}s | {self.performance} | video {self.fps} fps",flush=True)
                self.cpu_start,self.sample_start = cpu,now
                self.sample_inputs,self.sample_replays = self.inputs,0
            n = len(self.cleared)
            elapsed = max(.001,now-self.start)
            metrics = {"Updated":time.strftime("%H:%M:%S"),"State":self.phase.value,
                       "Level":self.level or "—","Expected":self.expected or "—",
                       "Cleared":n,"Levels/hour":round(n*3600/elapsed,1),
                       "Seconds per clear":round(elapsed/n,1) if n else "—",
                       "Queue preview matches":f"{self.matches} / {self.inputs}",
                       "Recovered stalls":f"{self.recovered} / {self.recoveries}",
                       "Recovery stage":self.stage,"Manual pauses":self.pauses,
                       "Video FPS":self.fps,"Unconfirmed":", ".join(sorted(
                           getattr(self,"list_pending",self.record.answers-self.record.confirmed))) if self.record else "—",
                       "Dropped writes":self.history.dropped,**self.performance}
        if metrics or kind:
            self.history.put((self.run,time.time(),self.level,self.wheel,kind,payload,metrics))

    def enter(self, phase):
        self.phase = phase
        self.log("state",phase.value)

    def progress(self, verified=True):
        if verified and self.stage:
            self.recovered += 1
            self.log("recovered",self.stage)
        self.activity = self.clock()
        if verified:
            self.stage = 0
            self.wakes.clear()

    def clear(self, level):
        if level not in self.cleared:
            self.cleared.add(level)
            self.log("clear",dict(elapsed=self.clock()-self.start,
                                  duration=self.clock()-self.board_start,
                                  final=self.record.snapshot() if self.record else {}))
        self.surface = None
        self.level, self.expected = level, level+1
        self.record, self.wheel, self.opened = None, "", None
        self.progress()
        self.enter(Phase.NAV)

    def permits(self, level):
        if self.expected is not None:
            return self.expected == level
        if self.opened is not None:
            return self.opened == level
        return self.record is None or level in (self.level,self.level+1)

    def resync_home(self, level):
        """Forget stale board identity after a verified home transition."""
        old = self.opened or self.expected or self.level
        self.record = self.expected = self.surface = None
        self.level = self.opened = level
        self.wheel = ""
        self.list_pending = set()
        self.health.clear()
        self.launch = False
        self.progress()
        self.enter(Phase.NAV)
        self.log("home_resync",dict(previous=old,opened=level))
        print(f"Home verified on three frames. Resynced {old} to {level}.",flush=True)

    def opening(self, level):
        if not self.permits(level):
            raise ConflictingBoard
        self.expected, self.opened = None, level
        self.enter(Phase.NAV)

    def bind(self, level, wheel, record):
        if not self.permits(level):
            return False
        self.opened = None
        if self.record is not record:
            if self.record and level == self.level+1:
                self.clear(self.level)
            self.level, self.record, self.expected = level, record, None
            self.wheel = "".join(sorted(g.letter for g in wheel))
            self.surface = None
            self.board_start = self.clock()
            self.health.clear()
            self.log("board",dict(answers=sorted(record.answers),
                                  centers=[(g.letter,g.center) for g in wheel]))
            self.enter(Phase.BANK)
        return True

    def remember(self, image, wheel):
        if self.record and self.wheel == "".join(sorted(g.letter for g in wheel)):
            self.surface = (image, tuple(wheel))
            self.surface_time = time.time()

    def same_board(self, image, matches):
        """Compare live ring and board interior, excluding the animated timer."""
        if not self.surface or not self.record or self.expected or self.opened:
            return False
        previous, wheel = self.surface
        if previous.shape != image.shape or not matches(previous,image,wheel,None):
            return False
        return self.stable_interior(previous,image)

    @staticmethod
    def stable_interior(previous,image):
        import numpy as np
        if previous.shape != image.shape:
            return False
        region = slice(round(.13*len(image)), round(.53*len(image)), 2)
        old, new = previous[region,::2], image[region,::2]
        return bool(old.std()>20 and np.mean(np.abs(old.astype(np.int16)-new)>25)<.01)

    def careful(self):
        return (any(self.health) or (not self.health and
                (self.level,self.wheel) in self.history.slow))

    def sent(self, word, verdict, path, seconds, delayed):
        if self.phase in (Phase.RECOVER,Phase.SCAN):
            self.enter(Phase.BANK)
        self.health.append(verdict=="mismatch" or delayed or seconds>3)
        self.inputs += 1
        if hasattr(self,"list_pending") and verdict!="submitted":
            self.sample_replays += 1
        self.matches += verdict=="match"
        self.log(verdict or "unknown",dict(word=word,path=path,seconds=round(seconds,3),
                                          delayed=delayed,words=self.record.snapshot()))

    def tick(self, frame):
        dt = frame.info.get("native_frame_interval")
        if isinstance(dt,(float,int)) and dt>0:
            self.fps = round(1/dt,1)
        self.log()

    def escalate(self, stage):
        if stage <= self.stage:
            return False
        if not self.stage:
            self.recoveries += 1
        self.stage = stage
        self.enter(Phase.RECOVER)
        self.log("stall",stage)
        return stage in (60,90,120,180)

    def wake(self, first):
        if not first or first in self.wakes:
            return False
        self.wakes.add(first)
        self.activity = self.clock()
        self.stage = 0
        self.enter(Phase.SCAN)
        return True


class ConflictingBoard(Exception):
    """Do not send a gesture when live evidence conflicts with navigation."""


class EntranceBlocked(Exception):
    """Exhausted an automatic budget, distinct from a user's F12 pause."""


def consensus(native, frame, cmd, guard):
    """Passive recognition only. Never reuse the returned frame for a tap."""
    from wordscaper.vision.startup import game_screen_ready
    try:
        guard()
        first = game_screen_ready(frame,cmd)
        if first is None:
            return None
        guard()
        newer = native.capture_fresh(frame,timeout=1.5)
        if (newer is None or newer.info.get("native_frame_id",-1)
                <= frame.info.get("native_frame_id",-1)):
            return None
        second = game_screen_ready(newer,cmd)
        guard()
        return first if first==second else None
    except ValueError:
        return None


def numbered_game(frame, cmd, control):
    """Restrict a recovery launch to the current positively identified board."""
    if not control.record or control.expected:
        return False
    from wordscaper.vision.startup import game_screen_ready
    try:
        return game_screen_ready(frame,cmd) == f"Level {control.level} puzzle"
    except (RuntimeError,ValueError,OSError):
        return False
