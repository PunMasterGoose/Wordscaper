"""Live, atomic navigation diagnostics. No screenshots are needed after a stall."""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

_monitor = ContextVar("navigation_monitor", default=None)


class NavigationMonitor:
    def __init__(self, directory):
        self.directory = directory
        self.last_image = -float("inf")
        self.frame_id = 0
        self.saved_frame = 0
        self.started = time.monotonic()
        self.history = []
        self.stack = []
        self.ocr_calls = 0
        self.ocr_hits = 0

    def _atomic(self, name, writer):
        # A file opened by a Windows image viewer may temporarily reject
        # replacement. Keep the last complete screenshot and keep playing.
        path = self.directory / name
        temp = path.with_name(path.name + ".tmp")
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            writer(temp)
            os.replace(temp, path)
            return True
        except OSError:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
            return False

    def status(self, phase, *, running, elapsed=None):
        record = dict(phase=phase, running=running, elapsed_seconds=elapsed,
                      updated_at=time.time(), frame_id=self.frame_id,
                      screenshot_frame_id=self.saved_frame,
                      scan_seconds=round(time.monotonic()-self.started, 3),
                      ocr_launches=self.ocr_calls, ocr_cache_hits=self.ocr_hits,
                      phase_path=list(self.stack),
                      recent_phases=self.history[-16:])
        self._atomic("navigation_timing.json", lambda p: p.write_text(
            json.dumps(record, indent=2), encoding="utf-8"))

    def capture(self, frame, phase):
        self.frame_id += 1
        self.started = time.monotonic()
        self.history.clear()
        self.ocr_calls = self.ocr_hits = 0
        # Publish before OCR, not when it finally returns. Limit PNG writes
        # during quick animation polling while still showing the latest state.
        if self.started-self.last_image >= 1.2:
            if self._atomic("navigation_live.png", lambda p: frame.save(
                    p, format="PNG", compress_level=1)):
                self.last_image = self.started
                self.saved_frame = self.frame_id
        self.status(phase, running=True)

    @contextmanager
    def phase(self, name):
        start = time.monotonic()
        self.stack.append(name)
        self.status(name, running=True)
        try:
            yield
        finally:
            elapsed = round(time.monotonic()-start, 3)
            self.history.append(dict(phase=name, seconds=elapsed))
            self.history = self.history[-16:]
            self.stack.pop()
            # If an inner OCR call returned, the enclosing detector may
            # still be running. Preserve its name rather than showing idle.
            if self.stack:
                self.status(self.stack[-1], running=True)
            else:
                self.status(name, running=False, elapsed=elapsed)
            if elapsed >= 1.0:
                print(f"Navigation: {name} took {elapsed:.2f}s "
                      f"({self.ocr_calls} OCR launches, {self.ocr_hits} cached).", flush=True)


@contextmanager
def monitor_navigation(directory):
    monitor = NavigationMonitor(directory)
    token = _monitor.set(monitor)
    try:
        yield
    finally:
        monitor.status("idle", running=False)
        _monitor.reset(token)


def capture_navigation(frame, phase="classifying screen"):
    monitor = _monitor.get()
    if monitor is not None:
        monitor.capture(frame, phase)


@contextmanager
def navigation_phase(name):
    monitor = _monitor.get()
    if monitor is None:
        yield
    else:
        with monitor.phase(name):
            yield


def trace_navigation(name):
    def decorate(fn):
        @wraps(fn)
        def call(*args, **kwargs):
            with navigation_phase(name):
                return fn(*args, **kwargs)
        return call
    return decorate


def note_ocr(*, cached):
    monitor = _monitor.get()
    if monitor is not None:
        if cached:
            monitor.ocr_hits += 1
        else:
            monitor.ocr_calls += 1


def failure_timings():
    """Snapshot the running detector without reading files or raw OCR text."""
    monitor = _monitor.get()
    if monitor is None:
        return {}
    return dict(scan_seconds=round(time.monotonic()-monitor.started,3),
                ocr_launches=monitor.ocr_calls,ocr_cache_hits=monitor.ocr_hits,
                recent_phases=list(monitor.history))
