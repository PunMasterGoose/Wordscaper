"""Reused, previously tested PyMobileDevice3 native iPhone transport primitives."""
import asyncio
import base64
import ctypes
import json
import os
import socket
import threading
import time
from urllib.request import build_opener, ProxyHandler
from contextlib import suppress
from collections import deque
from statistics import median

from PIL import Image
import numpy as np


class NativeConnectionLost(RuntimeError):
    """The current transport is unusable; abandon all pending gestures."""


def normalized_point(point, size):
    x, y = point
    w, h = size
    if w <= 0 or h <= 0 or not (0 <= x < w and 0 <= y < h):
        raise ValueError("Touch point outside the native screen.")
    return (x / w, y / h)


def read_message(stream):
    head = stream.read(4)
    if not head:
        raise EOFError("Native video stream closed.")
    if len(head) != 4:
        raise EOFError("Incomplete video header.")
    size = int.from_bytes(head, "big")
    if not 1 <= size <= 32 * 1024 * 1024:
        raise ValueError("Invalid native video message size.")
    body = stream.read(size)
    if len(body) != size:
        raise EOFError("Incomplete video packet.")
    return body[0], body[1:]


def _crop_geometry(fw, fh, display, small):
    """Crop encoder padding, compensate clear motion shrink, keep stable pixel coordinates."""
    dw, dh = int(display["width"]), int(display["height"])
    if dw <= 0 or dh <= dw or display.get("rotation", 0) % 360:
        raise ValueError("Native mode requires the iPhone in upright portrait orientation.")
    if fw >= fh:
        raise ValueError("Unexpected landscape video frame.")
    scale = min(1.0, fw / dw)
    cw, ch = min(fw, round(dw * scale)), min(fh, round(dh * scale))
    # Mirror upstream viewer's gray-padding detection. It only activates
    # when both dimensions have clearly collapsed, not on ordinary gray UI.
    gray = (np.abs(small.astype(np.int16) - 128) < 6).all(axis=2)
    cols = np.flatnonzero(gray[::4, :].mean(axis=0) < .6)
    rows = np.flatnonzero(gray[:, ::4].mean(axis=1) < .6)
    if len(cols) and len(rows):
        sw = round(cols[-1] / gray.shape[1] * fw)
        sh = round(rows[-1] / gray.shape[0] * fh)
        if .2 * fw < sw < .92 * fw and .2 * fh < sh < .92 * fh:
            # Preserve aspect ratio or reject ambiguous geometry.
            if abs((sw / sh) / (dw / dh) - 1) > .08:
                raise ValueError("Ambiguous motion crop; waiting for a stable frame.")
            cw, ch = sw, sh
    if abs((cw / ch) / (dw / dh) - 1) > .035:
        raise ValueError("Native frame aspect ratio does not match the display.")
    return cw, ch


def screen_image(image, display, width=720):
    """Reference conversion for compatibility and ambiguous motion padding."""
    fw, fh = image.size
    dw, dh = int(display["width"]), int(display["height"])
    small = np.asarray(image.resize((max(8, round(160 * fw / fh)), 160)))
    cw, ch = _crop_geometry(fw, fh, display, small)
    return image.crop((0, 0, cw, ch)).resize(
        (width, round(width * dh / dw)), Image.Resampling.BILINEAR)


def convert_frame(frame, display, width, *, fast=True):
    """Convert once to RGB. Keep the original padding and orientation safeguards."""
    started = time.monotonic()
    method = "pillow"
    pixels = None
    if fast and hasattr(frame, "to_ndarray"):
        try:
            import cv2
            pixels = frame.to_ndarray(format="rgb24")
        except (ImportError, AttributeError, TypeError, ValueError, RuntimeError):
            # Older PyAV builds can lack ndarray conversion for a pixel format.
            pixels = None
    rgb_done = time.monotonic()
    if pixels is None:
        source = frame.to_image()
        fw, fh = source.size
        rgb_done = time.monotonic()
        image = screen_image(source, display, width)
    else:
        fh, fw = pixels.shape[:2]
        dw, dh = int(display["width"]), int(display["height"])
        probe_size = (max(8, round(160 * fw / fh)), 160)
        small = cv2.resize(pixels, probe_size, interpolation=cv2.INTER_AREA)
        cw, ch = _crop_geometry(fw, fh, display, small)
        if cw < .92*fw and ch < .92*fh:
            # Complex motion shrink is rare. Recompute using the original
            # sampling kernel before trusting its touch coordinates.
            image = screen_image(Image.fromarray(pixels), display, width)
            method = "motion"
        else:
            target = (width, round(width * dh / dw))
            cropped = pixels[:ch,:cw]
            if (cw, ch) != target:
                kernel = cv2.INTER_AREA if width < cw else cv2.INTER_LINEAR
                cropped = cv2.resize(cropped, target, interpolation=kernel)
            image = Image.fromarray(np.ascontiguousarray(cropped))
            method = "opencv"
    image.info.update(native_rgb_seconds=rgb_done-started,
                      native_resize_seconds=time.monotonic()-rgb_done,
                      native_converter=method, native_source_size=[fw, fh])
    return image


class LatestDecodedFrame:
    """Single-slot handoff: decode all packets, convert only the latest image."""
    def __init__(self):
        self.condition = threading.Condition()
        self.pending = None
        self.epoch = 0
        self.closed = False
        self.replaced = 0

    def put(self, frame, display):
        with self.condition:
            if self.closed:
                return
            self.replaced += int(self.pending is not None)
            self.pending = (self.epoch, frame, display.copy(), time.monotonic())
            self.condition.notify()

    def get(self):
        with self.condition:
            while self.pending is None and not self.closed:
                self.condition.wait()
            if self.closed:
                return None
            item, self.pending = self.pending, None
            return item

    def reset(self):
        with self.condition:
            self.epoch += 1
            self.pending = None

    def close(self):
        with self.condition:
            self.closed = True
            self.pending = None
            self.condition.notify_all()


class VideoReader:
    """Read serve-web's local framed HEVC stream without a browser or window."""
    def __init__(self, port, width, latest_only=False):
        self.latest_only = latest_only
        self.fast_video = os.getenv("WORDSCAPER_CLASSIC_VIDEO") != "1"
        self.mailbox = LatestDecodedFrame() if latest_only else None
        self.converter = (threading.Thread(target=self.convert_latest, daemon=True)
                          if latest_only else None)
        self.url = f"http://127.0.0.1:{port}"
        self.width = width
        self.lock = threading.Condition()
        self.stop = threading.Event()
        self.image = None
        self.frame_id = 0
        self.last_publish = None
        self.publish_intervals = deque(maxlen=8)
        self.error = None
        self.online = False
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.opener = build_opener(ProxyHandler({}))

    def start(self):
        if self.converter is not None:
            self.converter.start()
        self.thread.start()

    def invalidate(self, error=None):
        # Lock order is always mailbox then published-image condition.
        # Reject conversions that were in flight across a stream reset.
        if self.mailbox is not None:
            with self.mailbox.condition:
                self.mailbox.reset()
                self.clear_image(error)
        else:
            self.clear_image(error)

    def clear_image(self, error=None):
        with self.lock:
            self.image = None
            self.last_publish = None
            self.publish_intervals.clear()
            self.error = error
            self.online = False
            self.lock.notify_all()

    def publish(self, image, decoded_at=None):
        with self.lock:
            now = time.monotonic()
            if self.last_publish is not None:
                self.publish_intervals.append(max(0.0,now-self.last_publish))
            self.last_publish = now
            self.frame_id += 1
            image.info['native_frame_id'] = self.frame_id
            image.info['native_published_at'] = now
            if len(self.publish_intervals)>=3:
                image.info['native_frame_interval'] = median(self.publish_intervals)
            if decoded_at is not None:
                image.info['native_conversion_age'] = now - decoded_at
                image.info['native_replaced_images'] = self.mailbox.replaced
            self.image = image
            self.online = True
            self.error = None
            self.lock.notify_all()

    def convert_latest(self):
        while not self.stop.is_set():
            item = self.mailbox.get()
            if item is None:
                return
            epoch, frame, display, decoded_at = item
            try:
                wait = time.monotonic() - decoded_at
                image = convert_frame(frame, display, self.width, fast=self.fast_video)
                image.info["native_queue_seconds"] = wait
                image.info["native_decode_seconds"] = display.get("decode_seconds")
            except Exception as exc:
                with self.mailbox.condition:
                    if epoch == self.mailbox.epoch and not self.mailbox.closed:
                        self.clear_image(str(exc))
                continue
            with self.mailbox.condition:
                if (epoch == self.mailbox.epoch and not self.mailbox.closed
                        and not self.stop.is_set()):
                    self.publish(image, decoded_at)

    def run(self):
        import av
        while not self.stop.is_set():
            try:
                with self.opener.open(self.url + "/codec", timeout=5) as response:
                    config = json.load(response)
                display = config["display"].copy()

                def decoder():
                    codec = av.CodecContext.create("hevc", "r")
                    codec.extradata = base64.b64decode(config["description"], validate=True)
                    codec.thread_count = 1
                    codec.open()
                    return codec

                codec = decoder()
                with self.opener.open(self.url + "/stream.bin", timeout=12) as stream:
                    # The first key may be cached. Wait for the live reset key
                    # before publishing a frame or allowing input.
                    live = False
                    reconfigured = False
                    while not self.stop.is_set():
                        kind, data = read_message(stream)
                        if kind == 3:
                            config = json.loads(data)
                            display = config["display"].copy()
                            codec = decoder()
                            live = False
                            reconfigured = True
                            self.invalidate()
                            continue
                        if kind == 4:
                            display["rotation"] = json.loads(data)["rotation"]
                            self.invalidate()
                            continue
                        if kind == 5:
                            state = json.loads(data)
                            if not state["online"]:
                                self.invalidate("Device video offline.")
                            if state.get("disconnected"):
                                raise EOFError("iPhone disconnected.")
                            continue
                        if kind not in (0, 1, 2):
                            continue
                        if kind == 2:
                            codec = decoder()
                            if self.mailbox is not None:
                                self.invalidate()
                            live = True
                            reconfigured = False
                        elif kind == 0 and reconfigured:
                            live = True
                            reconfigured = False
                        if not live:
                            continue
                        decode_start = time.monotonic()
                        frames = codec.decode(av.Packet(data))
                        decode_seconds = time.monotonic()-decode_start
                        for frame in frames:
                            if self.mailbox is not None:
                                self.mailbox.put(frame, dict(display, decode_seconds=decode_seconds))
                                continue
                            try:
                                image = screen_image(frame.to_image(), display, self.width)
                            except ValueError as exc:
                                self.invalidate(str(exc))
                                continue
                            self.publish(image)
            except Exception as exc:
                self.invalidate(str(exc))
                self.stop.wait(.6)

    def capture(self, timeout=8, after_id=None):
        deadline = time.monotonic() + timeout
        with self.lock:
            while not self.online or self.image is None or (after_id is not None and self.frame_id<=after_id):
                remaining = deadline - time.monotonic()
                if self.stop.is_set() or remaining <= 0:
                    if after_id is not None and self.online and not self.stop.is_set():
                        raise TimeoutError('No new native video frame yet.')
                    raise RuntimeError(f"No usable native frame: {self.error or 'waiting for video'}")
                self.lock.wait(min(.2, remaining))
            return self.image.copy()

    def close(self):
        self.stop.set()
        self.invalidate("Video reader stopped.")
        if self.mailbox is not None:
            self.mailbox.close()
        if self.thread.ident is not None:
            self.thread.join(timeout=13)
        if (self.converter is not None and self.converter.ident is not None
                and self.converter.is_alive()):
            self.converter.join(timeout=2)


async def _stop_video_service(service):
    """Drain the screen-stream task without masking the session's real failure."""
    if not service.done():
        service.cancel()
    try:
        await service
    except asyncio.CancelledError:
        pass
    except Exception as exc:
        # A failed tunnel can make pymobiledevice3's shutdown RPC fail too.
        # That secondary cleanup error must not replace NativeConnectionLost.
        print(f"Native video service cleanup warning: {exc}", flush=True)


class NativeIOS:
    supports_held_tap = True

    def __init__(self, reader, hid, loop, events, check=lambda: None):
        self.reader, self.hid, self.loop = reader, hid, loop
        self.start_event, self.move_event, self.end_event = events
        self.check = check

    def capture(self):
        self.check()
        try:
            image = self.reader.capture()
            published = image.info.get("native_published_at")
            if published is not None and time.monotonic()-published > 2.0:
                # Before a new gesture, do not accept an arbitrarily old
                # snapshot just because the reader is still marked online.
                print("Native video stale; waiting for a new frame before input.",flush=True)
                try:
                    image = self.reader.capture(timeout=3,after_id=image.info.get("native_frame_id"))
                except TimeoutError as exc:
                    raise NativeConnectionLost("Native video stopped publishing fresh frames") from exc
            return image
        except RuntimeError as exc:
            raise NativeConnectionLost(str(exc)) from exc

    def capture_fresh(self, previous, timeout=.65):
        """Wait for the decoder to publish a different frame, not a copy."""
        self.check()
        try:
            return self.reader.capture(timeout=timeout,after_id=previous.info.get("native_frame_id"))
        except TimeoutError:
            return None
        except RuntimeError as exc:
            raise NativeConnectionLost(str(exc)) from exc

    def send(self, point, event):
        started = time.perf_counter()
        future = asyncio.run_coroutine_threadsafe(
            self.hid.send_digitizer(*point, event), self.loop)
        try:
            future.result(timeout=4)
        except Exception as exc:
            future.cancel()
            raise NativeConnectionLost(f"Native touch transmission failed: {exc}") from exc
        elapsed = time.perf_counter()-started
        if elapsed >= .12:
            print(f"Native HID send acknowledgement took {elapsed:.2f}s.",flush=True)

    def tap(self, frame, point, *, hold=.06):
        self.check()
        p = normalized_point(point, frame.size)
        if not .04 <= hold <= .25:
            raise ValueError("Tap duration must be between 40 and 250 ms.")
        # Always send END, including when pausing or an event fails.
        # Recovery may use a slightly longer stationary contact, with the
        # same explicit POSITION event used for reliable wheel selection.
        try:
            self.send(p, self.start_event)
            if hold > .06:
                time.sleep(hold/2)
                self.check()
                self.send(p, self.move_event)
                time.sleep(hold/2)
            else:
                time.sleep(hold)
            self.check()
        except NativeConnectionLost:
            # Never submit more events through a dead transport.
            raise
        except BaseException:
            with suppress(NativeConnectionLost):
                self.send(p, self.end_event)
            raise
        else:
            self.send(p, self.end_event)

    def swipe(self, frame, xs, ys, start, end, confirm_start, confirm_end, guard,
              retry=0, release_delay=.20, fast=False, duration_scale=1.0):
        a = normalized_point((xs[start[1]], ys[start[0]]), frame.size)
        b = normalized_point((xs[end[1]], ys[end[0]]), frame.size)
        count = max(abs(end[0]-start[0]), abs(end[1]-start[1]))
        steps = max(5, count * 2) if fast else max(10, count * 4)
        # Cycle through slower profiles after an unsuccessful board pass.
        # Keep the exact same path and always release in finally.
        profile = (1., 1.8, 2.8)[retry % 3]
        duration = max(.08, count * .018) if fast else max(.12, count * .026) * profile
        if not fast and not retry:
            duration *= max(.70, min(1.0, duration_scale))
        if retry and not fast:
            print(f"Native recovery swipe: speed profile {profile:.1f}x duration.",flush=True)
        p = a
        # A gesture recognizer may not activate for a stationary finger.
        # Start a real drag with a short movement inside the FIRST cell,
        # never crossing into the next cell before visual confirmation.
        lead = .18 / max(1, count)
        print(f"Native touch: ({a[0]:.4f}, {a[1]:.4f}) -> "
              f"({b[0]:.4f}, {b[1]:.4f}); frame {frame.width}x{frame.height}.", flush=True)
        started = False
        try:
            guard()
            started = True
            self.send(a, self.start_event)
            if confirm_start is not None:
                for fraction in (lead/2, lead):
                    guard()
                    time.sleep(.035)
                    p = tuple(x+(y-x)*fraction for x,y in zip(a,b))
                    self.send(p, self.move_event)
            else:
                # Absolute touch needs no cursor aiming. Match the working
                # standalone Indigo drag: one uninterrupted start-to-end motion.
                # Verify the complete selection while still held instead.
                lead = 0.
                print("Native continuous swipe; verifying at endpoint.", flush=True)
            last_report = time.monotonic()
            def hold():
                nonlocal last_report
                guard()
                now = time.monotonic()
                if now-last_report >= .08:
                    self.send(p, self.move_event)
                    last_report = now
            if confirm_start is not None:
                time.sleep(.07)
                confirm_start(hold)
            for i in range(1, steps+1):
                guard()
                time.sleep(duration/steps)
                fraction = lead+(1-lead)*i/steps
                p = b if i == steps else tuple(x + (y-x)*fraction for x,y in zip(a,b))
                self.send(p, self.move_event)
            last_report = time.monotonic()
            print("Native swipe reached endpoint; checking selection bubble.", flush=True)
            confirm_end(hold)
        except NativeConnectionLost:
            raise
        except BaseException:
            if started:
                with suppress(NativeConnectionLost):
                    self.send(p, self.end_event)
            raise
        else:
            if started:
                self.send(p, self.end_event)
        time.sleep(release_delay)

