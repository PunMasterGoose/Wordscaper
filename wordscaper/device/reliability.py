"""Numbered-puzzle evidence shared by the independent input routes."""
from dataclasses import dataclass, field
from collections import Counter
import json
from pathlib import Path


@dataclass
class BoardRecord:
    answers: frozenset
    attempts: dict = field(default_factory=dict)
    confirmed: set = field(default_factory=set)
    previews: dict = field(default_factory=dict)
    reopened: set = field(default_factory=set)
    trials: set = field(default_factory=set)
    colors: set = field(default_factory=set)
    supervisor: object = field(default=None,repr=False,compare=False)

    def confirm(self, word):
        self.confirmed.add(word)
        if self.supervisor and self.supervisor.record is self:
            self.supervisor.log("confirmed",self.snapshot())

    def last_untried(self):
        remaining = self.answers - self.confirmed - self.attempts.keys()
        if len(remaining) == 1 and len(self.attempts) >= 3:
            return next(iter(remaining))
        return None

    def restore(self, attempts, confirmed):
        for word, count in self.attempts.items():
            attempts[word] = max(attempts.get(word, 0), count)
        confirmed.update(self.confirmed)

    def sent(self, word, count, verdict):
        self.attempts[word] = max(self.attempts.get(word, 0), count)
        self.previews[word] = verdict
        if self.supervisor and self.supervisor.record is self:
            self.supervisor.log("submission",dict(word=word,count=count,preview=verdict))

    def status(self, word):
        if word in self.confirmed:
            return "confirmed"
        if word not in self.attempts:
            return "unattempted"
        return {"match": "preview verified", "mismatch": "retry required"}.get(
            self.previews.get(word), "submitted")

    def snapshot(self):
        return {w: [self.status(w), self.attempts.get(w, 0)]
                for w in sorted(self.answers | self.attempts.keys())}


@dataclass
class Session:
    records: dict = field(default_factory=dict)
    supervisor: object = None
    stage: int = 0
    reconnected: bool = False
    stale: int = 0
    # Preserve the retry budget across a USB restart, never tap coordinates.
    stalled_entrance: int | None = None
    entrance_retry_sent: bool = False

    def board(self, level, letters, answers):
        if not level or not letters or not answers:
            return None
        if self.supervisor and not self.supervisor.permits(level):
            from .supervisor import ConflictingBoard
            raise ConflictingBoard
        key = (level, "".join(sorted(letters)))
        if key not in self.records:
            if len(self.records) >= 4:
                self.records.pop(next(iter(self.records)))
            self.records[key] = BoardRecord(frozenset(answers),supervisor=self.supervisor)
        return self.records[key]

    def progress(self):
        self.stage = self.stale = 0
        self.reconnected = False

    def next_stage(self, seconds, exhausted=False):
        # Repeated local failures can bring forward one reset. They cannot
        # postpone the overall deadline or cause a burst of restarts.
        target = max((n for n in (5,10,20,30,45,60,90,120,180) if seconds >= n), default=0)
        if exhausted and self.stage < 45:
            target = max(target, 45)
        if target <= self.stage:
            return 0
        self.stage = target
        return target


def unique_missing(lexicon, letters, pattern, excluded):
    if "_" not in pattern or sum(c.isalpha() for c in pattern) < 2:
        return None
    matches = {w for w in lexicon.candidates(letters, len(pattern))
               if w not in excluded and all(a == "_" or a == b for a,b in zip(pattern,w))}
    return next(iter(matches)) if len(matches) == 1 else None


def save_verified(path, level, letters, word):
    """Append only independently read words. Never rewrite the shipped bank."""
    try:
        with Path(path).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps([level, letters, word]) + "\n")
    except OSError as exc:
        print(f"Could not save supplemental answer: {exc}", flush=True)


def supplements(path, lexicon):
    result = {}
    try:
        with Path(path).open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    level, letters, word = json.loads(line)
                    if (type(level) is int and isinstance(letters, str) and isinstance(word, str)
                            and len(word) >= 3 and word in lexicon.words and not Counter(word)-Counter(letters)):
                        result.setdefault((level, letters), set()).add(word)
                except (ValueError, TypeError):
                    continue
    except (OSError, UnicodeError):
        pass
    return result
