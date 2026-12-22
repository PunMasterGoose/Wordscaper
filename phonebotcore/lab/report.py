"""Local run history with bounded screenshot retention and progress watchdog."""
from collections import deque
from datetime import datetime, timezone
import json
import re
import time


class EndRun(BaseException):
    """Leave even a solver that normally retries broad Exception failures."""


class Run:
    def __init__(self, root, duration, stall, *, clock=time.monotonic):
        self.id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        self.path = root/self.id
        self.path.mkdir(parents=True,exist_ok=False)
        self.clock = clock
        self.start = self.last = clock()
        self.duration, self.stall = duration, stall
        self.last_sample = float("-inf")
        self.frames = deque(maxlen=15)
        self.counts = {}
        self.levels = set()
        self.words = 0
        self.recoveries = 0
        self.recovering = False
        self.log = (self.path/"events.jsonl").open("w",encoding="utf-8")
        self.event("start",duration_seconds=duration,stall_seconds=stall)

    def event(self, action, **data):
        self.counts[action] = self.counts.get(action,0)+1
        self.log.write(json.dumps(dict(seconds=round(self.clock()-self.start,3),
                                       action=action,**data),default=str)+"\n")
        self.log.flush()

    def sample(self, frame):
        now = self.clock()
        if now-self.last_sample >= 1:
            self.frames.append((now-self.start,frame.copy()))
            self.last_sample = now
        self.latest = frame

    def progress(self):
        self.last = self.clock()
        if self.recovering:
            self.recoveries += 1
            self.recovering = False

    def line(self, line):
        self.event("console",text=line)
        if re.match(r"^(?:Bank-first confirmed |Wheel recovery confirmed |Red crossword confirmed |Word Drop confirmed |Confirmed )[A-Z]+\b",line):
            self.words += 1
            self.progress()
        hit = re.search(r"\bLevel (\d+) complete(?:\.| after )",line)
        if hit and hit[1] not in self.levels:
            self.levels.add(hit[1])
            self.progress()
        if line.startswith("Recovery: fresh scan"):
            self.recovering = True

    def guard(self):
        now = self.clock()
        if now-self.start >= self.duration:
            raise EndRun("duration reached")
        if now-self.last >= self.stall:
            raise EndRun("stalled")

    def finish(self, reason):
        elapsed = self.clock()-self.start
        for i,(sec,frame) in enumerate(self.frames):
            frame.save(self.path/f"frame_{i:02d}_{sec:.1f}s.png")
        if hasattr(self,"latest"):
            self.latest.save(self.path/"last.png")
        self.event("end",reason=reason)
        self.log.close()
        data = dict(reason=reason,elapsed_seconds=round(elapsed,2),
                    seconds_without_progress=round(self.clock()-self.last,2),
                    reported_word_confirmations=self.words,
                    distinct_reported_level_completions=len(self.levels),
                    completed_levels=sorted(map(int,self.levels)),
                    recovery_sequences_followed_by_progress=self.recoveries,
                    events=self.counts)
        (self.path/"report.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
        return data


class Console:
    def __init__(self, run, stream):
        self.run,self.stream,self.pending = run,stream,""

    def write(self, text):
        self.stream.write(text)
        self.pending += text
        while "\n" in self.pending:
            line,self.pending = self.pending.split("\n",1)
            if line.strip():
                self.run.line(line)
        return len(text)

    def flush(self):
        self.stream.flush()
