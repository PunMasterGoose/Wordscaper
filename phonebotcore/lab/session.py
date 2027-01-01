"""Opt-in, bounded recordings of a live solver's existing device calls.

The recorder never requests a screenshot or generates input of its own.
Disk writes/PNG compression happen on a bounded background queue. Recorded
frames are evidence, not a simulation of how the game would react to new input.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager, redirect_stdout
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from queue import Queue, Empty, Full
import sys
from threading import Event, Lock, Thread
import time
import zipfile

from PIL import Image


MAX_BYTES = 128 * 1024 * 1024
MAX_LOG_BYTES = 8 * 1024 * 1024


def atomic_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temp, path)


class SessionRecorder:
    """A rolling local evidence buffer; slow disks must never block swipes."""
    def __init__(self, root, *, max_frames=120, interval=1.0, max_bytes=MAX_BYTES,
                 clock=time.monotonic):
        if not 1 <= max_frames <= 1000 or interval <= 0 or max_bytes <= 0:
            raise ValueError("Invalid session recording limits")
        self.path = Path(root) / ("ios_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f"))
        self.path.mkdir(parents=True, exist_ok=False)
        self.frames_path = self.path / "frames"
        self.frames_path.mkdir()
        self.max_frames, self.interval, self.max_bytes = max_frames, interval, max_bytes
        self.clock, self.started = clock, clock()
        self.queue = Queue(maxsize=24)
        self.closed = Event()
        self.failed = Event()
        self.lock = Lock()
        self.frame_lock = Lock()
        self.dropped = 0
        self.sequence = 0
        self.last_sample = -float("inf")
        self.last_key = self.last_ref = None
        self.last_image = None
        self.frames = deque()
        self.frame_bytes = 0
        self.reason = "recording"
        self.error = None
        self.archive_path = self.path.with_suffix(".zip")
        self.archive_error = None
        self.archive_ready = False
        self._manifest()
        self.worker = Thread(target=self._write_loop, name="session-recorder", daemon=True)
        self.worker.start()

    def elapsed(self):
        return round(self.clock()-self.started, 4)

    def _enqueue(self, event, frame=None):
        if self.closed.is_set() or self.failed.is_set():
            return False
        try:
            self.queue.put_nowait((event, frame))
            return True
        except Full:
            with self.lock:
                self.dropped += 1
            return False

    def event(self, kind, **data):
        self._enqueue(dict(seconds=self.elapsed(), event=kind, **data))

    @staticmethod
    def key(frame):
        ident = frame.info.get("native_frame_id")
        return ("native", ident) if ident is not None else ("object", id(frame))

    def frame(self, image, *, reason, force=False, capture_seconds=None, after_action=None):
        with self.frame_lock:
            return self._frame(image, reason=reason, force=force,
                               capture_seconds=capture_seconds, after_action=after_action)

    def _frame(self, image, *, reason, force, capture_seconds, after_action):
        if image is None or self.closed.is_set() or self.failed.is_set():
            return None
        key = self.key(image)
        now = self.clock()
        if key == self.last_key:
            return self.last_ref
        if not force and now-self.last_sample < self.interval:
            return None
        self.sequence += 1
        name = f"frames/frame_{self.sequence:07d}.png"
        event = dict(seconds=self.elapsed(), event="frame", path=name,
                     reason=reason, native_frame_id=image.info.get("native_frame_id"),
                     size=list(image.size), capture_seconds=capture_seconds,
                     after_action=after_action)
        # Transport health belongs beside the action and frame ID so offline
        # triage can distinguish a failed gesture from a starving video feed.
        for field in ("native_frame_interval","native_conversion_age","native_replaced_images",
                      "native_queue_seconds","native_decode_seconds","native_rgb_seconds",
                      "native_resize_seconds","native_converter","native_source_size"):
            if field in image.info:
                event[field] = image.info[field]
        if "native_published_at" in image.info:
            event["native_publish_age"] = max(0.0,time.monotonic()-image.info["native_published_at"])
        try:
            copy = image.copy()
        except Exception:
            return None
        if not self._enqueue(event, copy):
            return None
        self.last_key, self.last_ref, self.last_sample = key, name, now
        # Retain the last object for non-native frames so Python cannot reuse
        # its id and accidentally treat a different image as the same capture.
        self.last_image = image
        return name

    def _manifest(self):
        atomic_json(self.path/"session.json", {
            "schema": 1, "status": self.reason, "error": self.error,
            "elapsed_seconds": self.elapsed(), "dropped_queue_items": self.dropped,
            "retained_frame_bytes": self.frame_bytes,
            "max_frames": self.max_frames, "max_frame_bytes": self.max_bytes,
            "frames": list(self.frames),
        })

    def _save(self, event, image):
        final = self.path/event["path"]
        temp = final.with_suffix(".tmp")
        try:
            image.save(temp, format="PNG", compress_level=1)
            size = temp.stat().st_size
            if size > self.max_bytes:
                return False
            # Evict first so retained data stays within the configured bounds.
            # A locked file disables the recorder rather than growing forever.
            while self.frames and (len(self.frames) >= self.max_frames
                                   or self.frame_bytes+size > self.max_bytes):
                old = self.frames[0]
                (self.path/old["path"]).unlink(missing_ok=True)
                self.frames.popleft()
                self.frame_bytes -= old["bytes"]
            os.replace(temp, final)
            self.frames.append(dict(event, bytes=size))
            self.frame_bytes += size
            return True
        finally:
            temp.unlink(missing_ok=True)

    def _write_loop(self):
        log = self.path/"events.jsonl"
        stream = None
        try:
            stream = log.open("a", encoding="utf-8")
            while not self.closed.is_set() or not self.queue.empty():
                try:
                    event, image = self.queue.get(timeout=.15)
                except Empty:
                    continue
                if image is not None:
                    if not self._save(event, image):
                        event = dict(event, event="frame_skipped", reason="frame exceeds byte limit")
                line = json.dumps(event, default=str) + "\n"
                if stream.tell() + len(line.encode("utf-8")) > MAX_LOG_BYTES:
                    stream.close()
                    os.replace(log, self.path/"events.previous.jsonl")
                    stream = log.open("w", encoding="utf-8")
                stream.write(line)
                stream.flush()
                if image is not None:
                    self._manifest()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.failed.set()
            self.reason = "recording failed"
        finally:
            if stream is not None:
                stream.close()
            try:
                self._manifest()
            except OSError:
                pass
            # Only archive after the session has actually stopped and the
            # writer has closed its event stream. A disk failure during play
            # can end this thread early; close() handles that case.
            if self.closed.is_set():
                self._archive()

    def _archive(self):
        """Publish one complete, shareable ZIP without deleting originals."""
        if self.archive_ready or self.archive_error is not None:
            return
        temp = self.archive_path.with_suffix(".zip.tmp")
        try:
            # Re-publish the final inventory before packaging it, even when
            # the writer failed before close() could set its final state.
            self._manifest()
            with zipfile.ZipFile(temp, "w", allowZip64=True) as archive:
                for name in ("session.json", "events.previous.jsonl", "events.jsonl"):
                    path = self.path/name
                    if path.is_file():
                        archive.write(path, name, compress_type=zipfile.ZIP_DEFLATED,
                                      compresslevel=1)
                for entry in self.frames:
                    name = entry["path"]
                    # PNGs are already compressed: storing them is fast and
                    # avoids a second expensive compression pass on shutdown.
                    archive.write(self.path/name, name, compress_type=zipfile.ZIP_STORED)
            os.replace(temp, self.archive_path)
            self.archive_ready = True
        except Exception as exc:
            self.archive_error = f"{type(exc).__name__}: {exc}"
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass

    def close(self, reason="solver stopped"):
        if self.closed.is_set():
            return
        if not self.failed.is_set():
            self.reason = reason
        self.event("end", reason=reason)
        self.closed.set()
        # Packaging is after gameplay, not on the capture/input path.
        # Allow time for the bounded queue and up to ~144 MiB of evidence,
        # but do not hold a disconnected iPhone session open indefinitely.
        self.worker.join(timeout=20)
        if not self.worker.is_alive():
            self._archive()  # writer may have failed before close()


class RecordedTransport:
    """Transparent wrapper around the game's existing capture/input surface."""
    def __init__(self, device, recorder):
        self.device, self.recorder = device, recorder
        self.action_id = 0
        self.pending = None
        self.latest = None

    def attach(self, device):
        """Start a native stream in the same rolling recording."""
        if self.pending:
            self.recorder.event("after_action_missing", action_id=self.pending[0])
        self.pending = self.latest = None
        self.device = device
        # The new reader restarts frame IDs at one, but action IDs and
        # filenames must remain unique for the entire invocation.
        with self.recorder.frame_lock:
            self.recorder.last_key = self.recorder.last_ref = None
            self.recorder.last_image = None
            self.recorder.last_sample = -float("inf")
        self.recorder.event("native_stream", previous_actions=self.action_id)
        return self

    def __getattr__(self, name):
        return getattr(self.device, name)

    # PreviewCheck reads and clears this transport-owned state after each
    # swipe. Do not shadow it on the recording wrapper.
    @property
    def _pending_preview(self):
        return getattr(self.device, "_pending_preview", None)

    @_pending_preview.setter
    def _pending_preview(self, value):
        self.device._pending_preview = value

    def _capture(self, name, *args, **kwargs):
        start = self.recorder.clock()
        try:
            frame = getattr(self.device, name)(*args, **kwargs)
        except BaseException as exc:
            self.recorder.event("capture_error", method=name, error=str(exc),
                                seconds_spent=self.recorder.clock()-start)
            raise
        if frame is not None:
            self.latest = frame
            delay = self.recorder.clock()-start
            after = self.pending
            if after and self.recorder.key(frame) != after[1]:
                ref = self.recorder.frame(frame, reason="after_action", force=True,
                                          capture_seconds=delay, after_action=after[0])
                self.recorder.event("after_action", action_id=after[0], frame=ref,
                                    capture_seconds=delay)
                self.pending = None
            else:
                self.recorder.frame(frame, reason="sample", capture_seconds=delay)
        return frame

    def capture(self, *args, **kwargs):
        return self._capture("capture", *args, **kwargs)

    def capture_fresh(self, *args, **kwargs):
        return self._capture("capture_fresh", *args, **kwargs)

    def _input(self, method, frame, points, kwargs):
        if self.pending is not None:
            self.recorder.event("after_action_missing", action_id=self.pending[0])
            self.pending = None
        self.action_id += 1
        action_id = self.action_id
        ref = self.recorder.frame(frame, reason="before_action", force=True)
        coords = [list(map(int, point)) for point in points]
        details = {"hold_seconds": kwargs["hold"]} if method == "tap" and "hold" in kwargs else {}
        if method=="swipe_points":
            details.update({k:kwargs[k] for k in ("duration","start_hold","waypoint_hold","end_hold","fast") if k in kwargs})
        self.recorder.event("action_start", action_id=action_id, method=method,
                            before_frame=ref, points=coords, word=kwargs.get("target"), **details)
        start = self.recorder.clock()
        try:
            result = (self.device.tap(frame, points[0], **kwargs) if method == "tap"
                      else self.device.swipe_points(frame, points, **kwargs))
        except BaseException as exc:
            self.recorder.event("action_error", action_id=action_id, error=str(exc),
                                seconds_spent=self.recorder.clock()-start)
            raise
        if method=="swipe_points" and kwargs.get("require_preview") and result!="match":
            held = getattr(self.device,"missed_preview_frame",None)
            if held is not None and held.size==frame.size:
                self.recorder.frame(held,reason="unverified_held_preview",force=True,
                                    after_action=action_id)
        self.pending = (action_id, self.recorder.key(frame))
        self.recorder.event("action_end", action_id=action_id,
                            seconds_spent=self.recorder.clock()-start, result=str(result))
        return result

    def tap(self, frame, point, **kwargs):
        return self._input("tap", frame, [point], kwargs)

    def swipe_points(self, frame, points, **kwargs):
        return self._input("swipe_points", frame, points, kwargs)

    def console_line(self, text):
        self.recorder.event("console", text=text[:4000])
        if self.latest is not None and (
                text.startswith(("Recovery:", "Puzzle analysis stopped", "Home screen recognized",
                                 "Word Drop is still active", "Navigation:", "Tapped popup",
                                 "Level entrance recovery:", "Paused to avoid repeating taps", "LEVEL "))):
            ref = self.recorder.frame(self.latest, reason="navigation_evidence", force=True)
            self.recorder.event("navigation_evidence", text=text[:400], frame=ref)


class RecordingConsole:
    def __init__(self, transport, stream):
        self.transport, self.stream = transport, stream
        self.pending = ""
        self.lock = Lock()

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def write(self, text):
        with self.lock:
            result = self.stream.write(text)
            self.pending += text
            while "\n" in self.pending:
                line, self.pending = self.pending.split("\n", 1)
                if line.strip():
                    self.transport.console_line(line)
            self.pending = self.pending[-8000:]
            return result

    def flush(self):
        self.stream.flush()


@contextmanager
def record_session(device, root, *, max_frames=120):
    try:
        recorder = SessionRecorder(root, max_frames=max_frames)
    except (OSError, RuntimeError) as exc:
        print(f"Session recording unavailable ({exc}); normal gameplay continues.", flush=True)
        yield device
        return
    transport = RecordedTransport(device, recorder)
    print(f"Session recording: {recorder.path.resolve()}", flush=True)
    reason = "solver stopped"
    try:
        with redirect_stdout(RecordingConsole(transport, sys.stdout)):
            yield transport
    except BaseException as exc:
        import traceback
        reason = f"interrupted: {type(exc).__name__}"
        recorder.event("exception",exception_type=type(exc).__name__,
                       message=str(exc),traceback=traceback.format_exc())
        raise
    finally:
        if transport.pending:
            recorder.event("after_action_missing", action_id=transport.pending[0])
        recorder.close(reason)
        state = "writer still finishing" if recorder.worker.is_alive() else recorder.reason
        print(f"Session recording: {state}. {recorder.path.resolve()}", flush=True)
        if recorder.archive_ready:
            print(f"Session ZIP ready: {recorder.archive_path.resolve()}", flush=True)
        elif recorder.archive_error:
            print(f"Session ZIP failed: {recorder.archive_error}. Original files retained.", flush=True)
        else:
            print("Session ZIP still finishing; original files retained. Check the session folder.",
                  flush=True)


def replay_session(session, output, detector, *, limit=12, cmd=None, selection="recent"):
    """Run current detectors on recorded evidence without a connected device."""
    from .replay import inspect_frame

    root = Path(session).resolve()
    manifest = json.loads((root/"session.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != 1:
        raise ValueError("Unknown session format")
    frames = manifest["frames"]
    if selection == "actions":
        refs = set()
        for name in ("events.previous.jsonl", "events.jsonl"):
            log = root/name
            if not log.is_file():
                continue
            for line in log.read_text(encoding="utf-8").splitlines():
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue  # live writer may be finishing a line
                if event.get("event") == "action_start":
                    refs.add(event.get("before_frame"))
                elif event.get("event") == "after_action":
                    refs.add(event.get("frame"))
        frames = [entry for entry in frames if entry["path"] in refs]
    frames = frames[-limit:]
    if not frames:
        raise ValueError("No retained frames match the selection")
    results = []
    for entry in frames:
        start = time.perf_counter()
        row = dict(frame=entry["path"], recorded_seconds=entry["seconds"],
                   reason=entry["reason"])
        try:
            path = (root/entry["path"]).resolve()
            if not path.is_relative_to(root/"frames"):
                raise ValueError("Frame must be inside the session frames directory")
            with Image.open(path) as image:
                observed = inspect_frame(image.convert("RGB"), detector, cmd)
            row["observation"] = observed
        except Exception as exc:
            row["error"] = str(exc)
        row["analysis_seconds"] = round(time.perf_counter()-start, 4)
        results.append(row)
        print(entry["path"], row.get("observation",row.get("error")),
              f'{row["analysis_seconds"]:.3f}s', flush=True)
    report = {"session": str(root), "detector": detector, "selection": selection,
              "total": len(results), "errors": sum("error" in r for r in results),
              "ground_truth": False, "observations": results}
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output/"report.json", report)
    print(output/"report.json", flush=True)
    return int(bool(report["errors"]))
