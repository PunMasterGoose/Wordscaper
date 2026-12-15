"""English popup recognition. No fixed-coordinate fallback or network requests."""
from __future__ import annotations

import csv
import io
import json
import math
import re
import subprocess
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from wordscaper.vision.tesseract import resolve_tesseract_cmd


@lru_cache(maxsize=1)
def rules():
    path = Path(__file__).resolve().parents[2] / "data" / "popup_controls.json"
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Target:
    label: str
    center: tuple[int, int]


def _lines(frame, cmd):
    data = io.BytesIO()
    frame.convert("RGB").save(data, format="PPM")
    try:
        raw = subprocess.run(
            [cmd, "stdin", "stdout", "--psm", "11", "tsv"], input=data.getvalue(),
            capture_output=True, timeout=4, check=True,
        ).stdout.decode("utf-8", "replace")
    except (OSError, subprocess.SubprocessError):
        return []
    groups = {}
    for row in csv.DictReader(io.StringIO(raw), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["level"] != "5" or not row.get("text"):
            continue
        key = (row["block_num"], row["par_num"], row["line_num"])
        groups.setdefault(key, []).append(row)
    lines = []
    for group in groups.values():
        label = " ".join(w["text"] for w in group).upper().replace("’", "").replace("'", "")
        label = " ".join(re.findall("[A-Z0-9]+", label))
        x = min(int(w["left"]) for w in group)
        y = min(int(w["top"]) for w in group)
        right = max(int(w["left"])+int(w["width"]) for w in group)
        bottom = max(int(w["top"])+int(w["height"]) for w in group)
        confidence = min(float(w["conf"]) for w in group)
        lines.append((label, (x+right)//2, (y+bottom)//2, confidence))
    return lines


def _crosses(frame):
    """Find isolated light or dark diagonal crosses in upper panel corners."""
    w, h = frame.size
    gray = np.asarray(frame.convert("L").resize((360, round(360*h/w))), dtype=np.int16)
    height = len(gray)
    if height < 300:
        return []
    ys, xs = np.mgrid[int(.10*height):int(.54*height), 16:344]
    keep = (xs < 90) | (xs > 270)
    y, x = ys[keep], xs[keep]
    hits = []
    for radius in (5, 7, 9, 11, 14):
        arms = [gray[y+i*d, x+j*d] for d in (radius, radius//2)
                for i in (-1, 1) for j in (-1, 1)]
        gaps = [gray[y+i*d, x+j*d] for d in (radius, max(4, radius*3//4))
                for i, j in ((0, 1), (0, -1), (1, 0), (-1, 0))]
        arms.append(gray[y, x])
        score = np.maximum(np.min(arms, axis=0)-np.max(gaps, axis=0),
                           np.min(gaps, axis=0)-np.max(arms, axis=0))
        for index in np.flatnonzero(score >= 95):
            pt = (round(int(x[index])*w/360), round(int(y[index])*w/360))
            if all(abs(pt[0]-a)+abs(pt[1]-b) > .05*w for a, b in hits):
                hits.append(pt)
                if len(hits) > 1:
                    return hits
    return hits


def detect_circled_close(frame):
    """Find the white X in a thin white circle anywhere on a portrait frame.

    Match shape rather than the surrounding art or popup heading. The inner
    cross and ring must both be present, with dark gaps between them.
    Ambiguous (multiple distinct) matches are intentionally not actionable.
    """
    w, h = frame.size
    if w >= h or w < 160:
        return None
    width = 480
    height = round(width * h / w)
    rgb = np.asarray(frame.convert("RGB").resize((width, height)), dtype=np.int16)
    light = (rgb.min(axis=2) >= 165) & (rgb.max(axis=2) - rgb.min(axis=2) <= 65)
    # Tolerate antialiasing and video compression on the thin circular rim.
    near = np.asarray(Image.fromarray(light.astype("uint8") * 255)
                      .filter(ImageFilter.MaxFilter(3))) > 0
    cy, cx = np.nonzero(light)
    best = []
    for radius in range(10, 47):
        valid = ((cx >= radius + 1) & (cx < width - radius - 1)
                 & (cy >= radius + 1) & (cy < height - radius - 1))
        x, y = cx[valid], cy[valid]
        if not len(x):
            continue

        # The two diagonals reach about halfway from the center to the rim
        # in each axis. The four cardinal sectors must be empty.
        for fraction in (.29, .44):
            d = max(2, round(radius * fraction))
            keep = (near[y-d, x-d] & near[y-d, x+d]
                    & near[y+d, x-d] & near[y+d, x+d])
            x, y = x[keep], y[keep]
        for fraction in (.46, .70):
            d = max(3, round(radius * fraction))
            keep = ~(light[y-d, x] | light[y+d, x]
                     | light[y, x-d] | light[y, x+d])
            x, y = x[keep], y[keep]
        if not len(x):
            continue

        # A bare X, crossed-out text, and circular coin/hint icons fail
        # either the rim requirement or the empty cardinal sectors above.
        rim = np.zeros(len(x), dtype=np.int16)
        exact = np.zeros(len(x), dtype=np.int16)
        for i in range(24):
            angle = i * math.tau / 24
            dx, dy = round(radius * math.cos(angle)), round(radius * math.sin(angle))
            rim += near[y+dy, x+dx]
            exact += light[y+dy, x+dx]
        for index in np.flatnonzero((rim >= 23) & (exact >= (10 if radius < 16 else 14))):
            best.append((int(rim[index] + exact[index]), int(x[index]), int(y[index]), radius))
    if not best:
        return None
    best.sort(reverse=True)
    _, x, y, radius = best[0]
    if any(math.hypot(a-x, b-y) > max(radius, r) * .75
           for _, a, b, r in best[1:]):
        return None
    return Target("CIRCLED X", (round(x*w/width), round(y*h/height)))


def detect_popup(frame, tesseract_cmd=None):
    cmd = resolve_tesseract_cmd(tesseract_cmd, required=False)
    if not cmd or frame.width >= frame.height:
        return None
    lines = _lines(frame, cmd)
    # White letters on colored capsules often merge with their outline.
    gray = frame.convert("L")
    values = np.asarray(gray, dtype=np.int16)
    local = np.asarray(gray.filter(ImageFilter.BoxBlur(max(6, frame.width//55))))
    binary = Image.fromarray(np.where((values > 195) & (values-local > 30), 0, 255).astype("uint8"))
    # Crop away rounded panel borders that Tesseract groups with button text.
    left, top = round(frame.width*.16), round(frame.height*.33)
    body = binary.crop((left, top, frame.width-left, round(frame.height*.92)))
    for name, cx, cy, score in _lines(body, cmd):
        item = (name, cx+left, cy+top, score)
        if not any(item[0] == old[0] and abs(item[2]-old[2]) < .02*frame.height
                   and old[3] >= item[3] for old in lines):
            lines = [old for old in lines if old[0] != item[0] or abs(item[2]-old[2]) >= .02*frame.height]
            lines.append(item)
    policy = rules()
    text = " " + " ".join(label for label, *_ in lines) + " "
    text = re.sub(r"LEVEL [0-9]+ COMPLETE", "LEVEL COMPLETE", text)
    if any(" "+phrase+" " in text for phrase in policy["block_screen"]):
        return None
    # A unique, complete circled X does not need an OCR heading or a
    # particular location. The blocked-screen policy above still applies.
    circled = detect_circled_close(frame)
    if circled is not None:
        return circled
    if " LEVEL COMPLETE " in text and " TAP TO SKIP " in text:
        return None  # handled by the existing numbered results navigation
    allowed = set(policy["dismiss"]) - set(policy["never_target"])
    contexts = [key for key in policy["contextual"] if " "+key+" " in text]
    for key in contexts:
        allowed.update(policy["contextual"][key])
    choices = [Target(label, (x, y)) for label, x, y, conf in lines
               if label in allowed and conf >= 78 and .22*frame.width < x < .78*frame.width
               and .35*frame.height < y < .91*frame.height]
    if choices:
        return choices[0] if len(choices) == 1 else None
    headings = [(x, y) for label, x, y, conf in lines if conf >= 65
                and label in policy["close_icon_contexts"] and .14*frame.height < y < .74*frame.height]
    if headings:
        hits = _crosses(frame)
        if len(hits) == 1 and any(-.04*frame.height < y-hits[0][1] < .32*frame.height
                                  for x, y in headings):
            return Target("X", hits[0])
    return None


class PopupRetryState:
    """Suppress a persistent nonresponsive target on the same visual screen.

    A new screen or manual resume clears this latch. Never repeatedly tap a
    false-positive X just because the outer recovery loop restarted.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.target = self.screen = self.patch = None

    @staticmethod
    def _signature(frame,target):
        x,y = target.center
        r = max(10,round(frame.width*.07))
        screen = np.asarray(frame.convert("RGB").resize((72,156)),dtype=np.int16)
        patch = np.asarray(frame.crop((x-r,y-r,x+r,y+r)).convert("RGB")
                           .resize((48,48)),dtype=np.int16)
        return screen,patch

    def ignore(self,frame,target=None):
        if self.target is None:
            return False
        if target is not None and (target.label != self.target.label or
                max(abs(a-b) for a,b in zip(target.center,self.target.center)) > .02*frame.width):
            return False
        screen,patch = self._signature(frame,self.target)
        if np.mean(np.abs(self.screen-screen)) <= 5 and np.mean(np.abs(self.patch-patch)) <= 8:
            return True
        self.reset()
        return False

    def remember(self,frame,target):
        self.target = target
        self.screen,self.patch = self._signature(frame,target)


def clear_popups(native, frame, *, guard, tesseract_cmd=None, limit=3, retry_state=None):
    """Recheck on fresh frames. Never tap a persistent target twice."""
    seen = []
    for _ in range(limit+1):
        guard()
        if retry_state is not None and retry_state.ignore(frame):
            return frame
        target = detect_popup(frame, tesseract_cmd)
        if target is None:
            return frame
        if (len(seen) >= limit or any(
                old.label == target.label
                and max(abs(a-b) for a,b in zip(old.center, target.center)) <= .015*frame.width
                for old in seen)):
            if retry_state is not None:
                retry_state.remember(frame,target)
                print("Popup control unchanged after tap; suppressing this target until the screen changes.",flush=True)
                return frame
            raise ValueError("Popup still visible. Paused without repeating the tap.")
        fresh = native.capture_fresh(frame, timeout=.8)
        guard()
        if fresh is None:
            raise ValueError("No fresh video to confirm the popup.")
        second = detect_popup(fresh, tesseract_cmd)
        if second is None:
            return fresh
        if (fresh.size != frame.size or second.label != target.label
                or max(abs(a-b) for a,b in zip(second.center, target.center)) > .015*frame.width):
            if retry_state is not None:
                # An entrance animation can move the control. Re-enter the
                # normal state machine with the newer frame, without tapping.
                return fresh
            raise ValueError("Popup changed before tap. Paused.")
        guard()
        native.tap(fresh, second.center)
        print(f"Tapped popup control {second.label} at {second.center}.", flush=True)
        seen.append(second)
        time.sleep(.55)
        guard()
        frame = native.capture_fresh(fresh, timeout=1)
        if frame is None:
            raise ValueError("No fresh video after popup tap.")
    return frame

