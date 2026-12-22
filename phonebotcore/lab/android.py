"""Bounded ADB transport for a single explicitly selected local Android emulator."""
from __future__ import annotations

import io
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from PIL import Image


from .report import EndRun


class DeviceError(EndRun):
    pass


def adb_path():
    found = shutil.which("adb")
    if found:
        return found
    roots = [os.getenv("ANDROID_HOME"), os.getenv("ANDROID_SDK_ROOT"),
             Path.home()/"AppData"/"Local"/"Android"/"Sdk"]
    for root in filter(None, roots):
        path = Path(root)/"platform-tools"/("adb.exe" if os.name == "nt" else "adb")
        if path.is_file():
            return str(path)
    return "adb"


class Emulator:
    def __init__(self, serial, package, *, adb=None, execute=False, guard=lambda:None,
                 record=lambda *a,**kw:None, observe=lambda frame:None):
        if not re.fullmatch(r"emulator-[0-9]{4,5}", serial):
            raise ValueError("Use an explicit Android Emulator serial, e.g. emulator-5554.")
        if not re.fullmatch(r"[a-zA-Z][\w]*(?:\.[\w]+)+", package):
            raise ValueError("Invalid Android package")
        self.serial, self.package = serial, package
        self.adb = adb or adb_path()
        self.execute, self.guard, self.record, self.observe = execute, guard, record, observe
        self.frame_id = 0
        self.verified = False

    def call(self, *args, timeout=12):
        try:
            p = subprocess.run([self.adb,"-s",self.serial,*args],capture_output=True,
                               stdin=subprocess.DEVNULL,timeout=timeout,check=True)
        except subprocess.CalledProcessError as exc:
            raise DeviceError((exc.stderr or exc.stdout or b"ADB failed").decode(errors="replace")[:300]) from exc
        except (OSError,subprocess.TimeoutExpired) as exc:
            raise DeviceError(f"ADB unavailable or timed out: {exc}") from exc
        return p.stdout

    def shell(self, *args, **kw):
        return self.call("shell",*args,**kw).decode(errors="replace").strip()

    def connect(self):
        if self.shell("getprop","ro.kernel.qemu") != "1" and self.shell("getprop","ro.boot.qemu") != "1":
            raise DeviceError("Could not confirm an emulator. Refusing device access.")
        if not self.shell("pm","path",self.package).startswith("package:"):
            raise DeviceError(f"Install {self.package} on the test emulator first.")
        self.verified = True

    def focused(self):
        if not self.verified:
            raise DeviceError("Emulator not verified")
        windows = self.shell("dumpsys","window")
        return bool(re.search(r"mCurrentFocus=Window\{[^}\n]*\s"+re.escape(self.package)+r"/",windows))

    def launch(self):
        if not self.verified:
            raise DeviceError("Emulator not verified")
        self.guard()
        self.shell("am","start","-a","android.intent.action.MAIN","-c",
                   "android.intent.category.LAUNCHER","-p",self.package)
        for _ in range(20):
            self.guard()
            if self.focused():
                self.record("launch",package=self.package)
                return
            time.sleep(.35)
        raise DeviceError("Game did not reach the foreground")

    def capture(self):
        self.guard()
        if not self.focused():
            raise DeviceError("Game lost focus. No further input.")
        data = self.call("exec-out","screencap","-p")
        try:
            with Image.open(io.BytesIO(data)) as src:
                w,h = src.size
                if w >= h:
                    raise DeviceError("Use portrait orientation.")
                frame = src.convert("RGB").resize((720,round(720*h/w)),Image.Resampling.LANCZOS)
        except OSError as exc:
            raise DeviceError("Invalid ADB screenshot") from exc
        if not self.focused():
            raise DeviceError("Game lost focus during capture")
        self.frame_id += 1
        frame.info.update(native_frame_id=self.frame_id, physical=(w,h))
        self.observe(frame)
        return frame

    def capture_fresh(self, previous, timeout=.65):
        # ADB requests each image synchronously. Even a nonblocking preview
        # cannot be served from a native video queue on this transport.
        return None if timeout <= 0 else self.capture()

    def _points(self, frame, points):
        if not self.execute or not self.verified:
            raise DeviceError("Input is disabled.")
        w,h = frame.info["physical"]
        result = []
        for x,y in points:
            if not (0 <= x < frame.width and 0 <= y < frame.height):
                raise DeviceError("Refusing an out-of-bounds gesture")
            result.append((min(w-1,round(x*w/frame.width)),min(h-1,round(y*h/frame.height))))
        self.guard()
        if not self.focused():
            raise DeviceError("Focus changed before input")
        self.guard()
        return result

    def tap(self, frame, point):
        (x,y), = self._points(frame,[point])
        self.record("tap_attempt",point=[x,y])
        self.shell("input","tap",str(x),str(y))

    def swipe_points(self, frame, points, *, guard=lambda:None, target=None, **kwargs):
        if not 2 <= len(points) <= 32:
            raise DeviceError("Invalid swipe length")
        guard()
        path = self._points(frame,points)
        start, end = path[0],path[-1]
        # Keep the entire path in a single shell session. A succession of
        # input swipe commands would lift the finger between letters.
        commands = [f"cmd input touchscreen motionevent DOWN {start[0]} {start[1]}"]
        for (x,y),(a,b) in zip(path,path[1:]):
            steps = min(5,max(2,math.ceil(math.hypot(a-x,b-y)/100)))
            for i in range(1,steps+1):
                px,py = round(x+(a-x)*i/steps),round(y+(b-y)*i/steps)
                commands.append(f"cmd input touchscreen motionevent MOVE {px} {py}")
        up = f"cmd input touchscreen motionevent UP {end[0]} {end[1]}"
        guard()
        self.record("swipe_attempt",word=target,path=path)
        try:
            self.shell(" && ".join([*commands,up]),timeout=20)
        except BaseException:
            try:
                self.shell(up,timeout=3)
            except DeviceError:
                pass
            raise
        return "unknown"

    def snapshot(self, name):
        if not self.verified or not self.execute or not re.fullmatch(r"lab_[0-9_]+",name):
            raise DeviceError("Invalid snapshot request")
        reply = self.call("emu","avd","snapshot","save",name,timeout=60).decode(errors="replace")
        if "OK" not in reply or "KO" in reply:
            raise DeviceError(f"Snapshot was not confirmed: {reply[:200]}")
