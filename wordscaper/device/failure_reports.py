"""Bounded failure evidence for the user's configured report folder."""
from collections import deque
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
from queue import Queue, Empty, Full
import threading
import time


def identify_game(frame, cmd):
    """Read-only. Recognition here can never enable gameplay."""
    from wordscaper.vision.startup import game_screen_ready
    if frame.width >= frame.height:
        return None
    try:
        label = game_screen_ready(frame, cmd)
    except (ValueError, RuntimeError):
        label = None
    if label:
        return label
    # Timed orange boards can lose both heading and timer. Require a
    # repeated tile grid AND a complete physical ring in that same image.
    import numpy as np
    from wordscaper.vision.red_crossword import _square_boxes
    from wordscaper.vision.wheel import detect_wheel_letters, valid_wheel_ring
    rgb = np.asarray(frame.convert("RGB"))
    top = round(.13*frame.height)
    r,g,b = rgb[top:round(.53*frame.height)].transpose(2,0,1)
    boxes = _square_boxes((r>220)&(g>95)&(g<190)&(b<65),frame.width,top)
    orange = len(boxes)>=8 and len({y for x,y,w,h in boxes})>=3
    image = rgb[:,:,::-1].copy()
    wheel = detect_wheel_letters(image,tesseract_cmd=cmd,require_ring=True)
    if not wheel or not valid_wheel_ring([g.center for g in wheel], image.shape):
        return None
    if orange:
        return "Timed crossword"
    # A complete letter ring plus independently measured interlocking slots
    # also identifies a high-contrast board when heading OCR is unavailable.
    from wordscaper.vision.grid import detect_grid
    try:
        grid = detect_grid(image)
    except ValueError:
        return None
    across = {c for slot in grid.slots if slot.direction=="across" for c in slot.cells}
    down = {c for slot in grid.slots if slot.direction=="down" for c in slot.cells}
    if len(grid.slots)>=4 and len(across & down)>=3:
        return "Crossword with verified ring"
    return None


def atomic_write(path, data):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        temp.write_bytes(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class FailureReports:
    def __init__(self, folder, cmd=None):
        self.folder = Path(folder)
        self.cmd = cmd
        self.images = os.getenv("WORDSCAPER_FAILURE_IMAGES","1") != "0"
        self.events = deque(maxlen=100)
        self.jobs = Queue(maxsize=2)
        self.next_image = 0
        self.last = {}
        self.done = threading.Event()
        self.worker = threading.Thread(target=self.write,daemon=True,name="Wordscaper evidence")
        self.worker.start()

    def note(self, level, kind, payload):
        if not kind:
            return
        item = dict(time=time.strftime("%H:%M:%S"),level=level,event=kind)
        if kind in ("state","stall","recovered","reconnect"):
            item["detail"] = payload
        elif isinstance(payload,dict):
            for key in ("word","preview","count","seconds","delayed","duration"):
                if key in payload:
                    item[key] = payload[key]
        self.events.append(item)

    def submit(self, reason, control, frame, details):
        now = time.monotonic()
        if now-self.last.get(reason,float("-inf")) < 15:
            return
        record = control.record
        data = dict(timestamp=datetime.now().astimezone().isoformat(timespec="seconds"),
                    run=control.run,reason=reason,phase=control.phase.value,
                    level=control.level,expected=control.expected,opened=control.opened,
                    wheel=control.wheel,stage=control.stage,fps=control.fps,
                    words=record.snapshot() if record else {},events=list(self.events),
                    **details)
        data["image_status"] = "No frame"
        picture = fallback = None
        data["stage"] = details.get("recovery_target",control.stage)
        if frame is not None:
            data["frame"] = {k:frame.info[k] for k in (
                "native_frame_id","native_frame_interval","native_conversion_age",
                "native_replaced_images","native_decode_seconds") if k in frame.info}
            if not self.images:
                data["image_status"] = "Disabled"
            elif now < self.next_image:
                data["image_status"] = "Rate limited"
            else:
                picture = frame.copy()
                picture.info.clear()
                if (record and control.surface is not None and control.expected is None
                        and control.opened is None and getattr(control,"surface_time",None)):
                    fallback = (control.surface[0],control.surface_time)
        try:
            self.jobs.put_nowait((data,picture,fallback))
        except Full:
            return
        self.last[reason] = now
        if picture is not None:
            self.next_image = now+30

    def write(self):
        while not self.done.is_set() or not self.jobs.empty():
            try:
                data,frame,fallback = self.jobs.get(timeout=.15)
            except Empty:
                continue
            try:
                self.save(data,frame,fallback)
            except Exception as exc:
                print(f"Failure report skipped ({type(exc).__name__}). Play continues.",flush=True)
            finally:
                self.jobs.task_done()
                del frame,fallback

    def save(self,data,frame,fallback=None):
        # Reuse the oldest slot even after restarting the launcher.
        paths = [self.folder/f"Wordscaper-failure-{i}.txt" for i in range(1,4)]
        path = min(paths,key=lambda p:p.stat().st_mtime_ns if p.exists() else -1)
        if frame is not None:
            try:
                try:
                    label = identify_game(frame,self.cmd)
                except (ValueError,RuntimeError,OSError):
                    label = None
                source = "incident"
                if not label and fallback is not None:
                    from PIL import Image
                    image,stamp = fallback
                    # The failed frame remains private. Independently recognize
                    # the last bound puzzle and label it as historical evidence.
                    frame = Image.fromarray(image[:,:,::-1].copy())
                    label = identify_game(frame,self.cmd)
                    source = "previous verified board"
                    data["incident_frame_withheld"] = True
                    data["previous_board_time"] = datetime.fromtimestamp(stamp).astimezone().isoformat()
                if label:
                    data["image_source"] = source
                    # Exclude the status and notification area. Encode from
                    # pixels only, never carry over phone or file metadata.
                    crop = frame.crop((0,round(frame.height*.13),frame.width,
                                       round(frame.height*.94))).convert("RGB")
                    crop.thumbnail((900,1600))
                    crop.info.clear()
                    buffer = io.BytesIO()
                    crop.save(buffer,format="JPEG",quality=88)
                    blob = buffer.getvalue()
                    image = path.with_suffix(".jpg")
                    atomic_write(image,blob)
                    data.update(image_status=label,image=image.name,
                                image_sha256=hashlib.sha256(blob).hexdigest())
                else:
                    data["image_status"] = "Unrecognized screen withheld"
            except Exception as exc:
                data["image_status"] = "Image unavailable ("+type(exc).__name__+")"
        atomic_write(path,json.dumps(data,indent=2,default=str).encode("utf-8"))
        print(f"Failure report saved: {path.name} ({data['image_status']}).",flush=True)

    def close(self):
        self.done.set()
        self.worker.join(5)
