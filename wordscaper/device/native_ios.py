"""Wordscaper's native iPhone session and wheel-swipe input."""
from __future__ import annotations

import asyncio
import ctypes
import inspect
import os
import threading
import time
from contextlib import suppress
from pathlib import Path

from PIL import Image

from phonebotcore.ports import select_loopback_port

from .native_transport import (
    NativeConnectionLost,
    NativeIOS as _TransportNativeIOS,
    VideoReader,
    _stop_video_service,
    normalized_point,
)


class PauseRequested(Exception):
    pass


class StopRequested(Exception):
    pass


class PreviewCheck:
    """One swipe's selection evidence. Tile verification owns the frame loop."""

    def __init__(self, native, word, verdict, *, max_delay=.35, max_frames=6):
        self.verdict = verdict
        self.remaining = 0
        self.max_delay=max_delay
        pending = getattr(native, "_pending_preview", None)
        if isinstance(pending, tuple):
            native._pending_preview = None
            preview, released, last_id = pending
            if verdict == "unknown" and preview.target == word:
                self.preview = preview
                self.released = released
                self.last_id = last_id
                self.remaining = max_frames

    def observe(self, frame):
        if not self.remaining:
            return
        elapsed = time.monotonic() - self.released
        if elapsed > self.max_delay or frame.size != self.preview.size:
            self.remaining = 0
            return
        frame_id = frame.info.get("native_frame_id")
        if frame_id is None or frame_id <= self.last_id:
            return
        self.last_id = frame_id
        self.remaining -= 1
        # The bubble can disappear mid-animation. Only an exact positive
        # read changes the verdict, and it never confirms a board fill.
        if self.preview.read(frame) == self.preview.target:
            self.remaining = 0
            self.verdict = "match"
            print(f"Preview resolved {self.preview.target} at +{elapsed*1000:.0f}ms", flush=True)


class NativeIOS(_TransportNativeIOS):
    """Add arbitrary multi-point wheel drags to the proven Indigo transport."""

    def swipe_points(
        self,
        frame: Image.Image,
        points,
        *,
        guard=lambda: None,
        duration=None,
        start_hold=0.14,
        fast=False,
        target=None, wheel=None, accelerate=False,
        waypoint_hold=0.0, end_hold=.10, require_preview=False, word_drop=False, key_pass=False,
    ):
        self._pending_preview = None
        self.last_preview_text = None
        self.missed_preview_frame = None
        self.released_selection = None
        if len(points) < 2:
            raise ValueError("A word swipe needs at least two wheel letters.")
        # Use measured native publish cadence, not a fixed speed assumption.
        # If the stream slows, hold each intended glyph across a longer
        # interval; the healthy path keeps its original pacing.
        interval = getattr(frame,"info",{}).get("native_frame_interval",0)
        if isinstance(interval,(int,float)) and .10<=interval<=5:
            fast=False
            duration=max(duration or 0,.85,.23*(len(points)-1))
            start_hold=max(start_hold,min(.42,max(.25,1.8*interval)))
            waypoint_hold=max(waypoint_hold,min(.24,max(.12,interval)))
            end_hold=max(end_hold,min(.42,max(.25,1.8*interval)))
            print(f"Native video slow ({1/interval:.1f} fps); using deliberate contacts.",flush=True)
        if not (0 <= start_hold <= .5 and 0 <= waypoint_hold <= .3 and .10 <= end_hold <= .5):
            raise ValueError("Invalid bounded wheel contact holds.")
        normalized = [normalized_point(point, frame.size) for point in points]
        distances = [
            ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5
            for a, b in zip(points, points[1:])
        ]
        steps_per_segment = [max(2, min(5, round(distance / 48))) for distance in distances]
        total_steps = sum(steps_per_segment)
        total_duration = duration if duration is not None else max(0.42, min(0.70, 0.14 * (len(points) - 1)))
        # Keep every movement sample and both endpoint holds. Only the
        # first attempt uses a shorter drag and overlaps settling with capture.
        fast = fast and duration is None and os.getenv("WORDSCAPER_CLASSIC") != "1"
        if fast:
            total_duration *= .65 if accelerate else .80
        delay = max(0.015, total_duration / max(1, total_steps))
        preview = None
        if key_pass and (require_preview or word_drop or not target or not wheel
                         or frame.info.get("native_frame_id") is None):
            raise ValueError("Fast key pass requires a live numbered wheel without preview.")
        if not key_pass and target and wheel and (require_preview or os.getenv("WORDSCAPER_PREVIEW") != "0"):
            from wordscaper.vision.preview import SelectionPreview, WordDropPreview
            reader = WordDropPreview if word_drop else SelectionPreview
            preview = reader(frame, wheel, target)
        if require_preview and (preview is None or frame.info.get("native_frame_id") is None):
            raise ValueError("Answer-list play requires live preview frames.")
        verdict = "unknown"
        current = normalized[0]
        started = False
        mode = "key pass" if key_pass else "careful" if waypoint_hold else (("accelerated" if accelerate else "fast") if fast else "classic")
        print(f"Native word swipe ({mode}): " + " -> ".join(f"({x:.3f},{y:.3f})" for x, y in normalized), flush=True)
        try:
            guard()
            self.send(current, self.start_event)
            started = True
            # The first glyph was missed on the first real-device attempt:
            # the game accepted the remaining suffix as the bonus word LUSH.
            # Give the digitizer a short stationary contact and explicitly
            # publish a position event before beginning the inter-letter drag.
            if start_hold:
                time.sleep(start_hold * 0.5)
                guard()
                self.send(current, self.move_event)
                time.sleep(start_hold * 0.5)
                guard()
            for start, end, steps in zip(normalized, normalized[1:], steps_per_segment):
                for step in range(1, steps + 1):
                    guard()
                    fraction = step / steps
                    current = (
                        start[0] + (end[0] - start[0]) * fraction,
                        start[1] + (end[1] - start[1]) * fraction,
                    )
                    self.send(current, self.move_event)
                    time.sleep(delay)
                if waypoint_hold:
                    guard()
                    self.send(current,self.move_event)
                    time.sleep(waypoint_hold)
            # Hold the final wheel glyph briefly before lifting so the game has
            # time to register the complete path rather than a truncated drag.
            if require_preview:
                # Only evidence captured during this contact can submit a word.
                latest = frame
                held = time.monotonic()
                deadline = held + (6.0 if waypoint_hold >= .09 else 3.0)
                while time.monotonic() < deadline:
                    guard()
                    fresh = self.capture_fresh(latest, timeout=.10)
                    if fresh is None or fresh.info.get("native_frame_id",-1) <= latest.info["native_frame_id"]:
                        continue
                    latest = fresh
                    preview.observe(fresh)
                    self.last_preview_text = preview.history[-1]
                    verdict = preview.verdict()
                    if verdict == "match":
                        break
                    # A real prefix on a backed-up USB feed can precede
                    # the complete selection by several seconds.
                    if self.last_preview_text and target.startswith(self.last_preview_text):
                        deadline = held + 12.0
                    time.sleep(.025)
                if verdict != "match":
                    if latest is not frame:
                        # Retain the final held frame for the opt-in Lab recorder.
                        # Copying/encoding is deferred until after touch-up.
                        self.missed_preview_frame = latest
                    # No native cancel event. Retrace to deselect before
                    # lifting, and never credit a timeout or late text.
                    for point in reversed(normalized[:-1]):
                        guard()
                        current = point
                        self.send(current,self.move_event)
                        time.sleep(.09)
            elif preview is None or frame.info.get("native_frame_id") is None:
                time.sleep(end_hold)
            else:
                # Spend the existing endpoint hold observing two distinct
                # frames. No blocking camera or external OCR while touching.
                held = time.monotonic()
                latest = frame
                for offset in ((.038,.085) if end_hold==.10 else (.038,.085,end_hold-.015)):
                    time.sleep(max(0, held+offset-time.monotonic()))
                    guard()
                    fresh = self.capture_fresh(latest, timeout=0)
                    if fresh is not None:
                        latest = fresh
                        preview.observe(fresh)
                verdict = preview.verdict()
                time.sleep(max(0, held+end_hold-time.monotonic()))
            guard()
        except BaseException:
            if started:
                with suppress(NativeConnectionLost):
                    self.send(current, self.end_event)
            raise
        else:
            if started:
                self.send(current, self.end_event)
            if key_pass:
                return "submitted"
            released = time.monotonic()
            if require_preview:
                if verdict == "match":
                    self.released_selection = preview
                print(f"Held preview {verdict}: {self.last_preview_text or '?'} / {target}",flush=True)
                return verdict
            if preview is not None:
                # The USB feed can still be showing the penultimate letter
                # at lift. Reuse the existing settling window, never hold
                # the digitizer longer or accept a prefix as a match.
                late = False
                if verdict == "unknown" and frame.info.get("native_frame_id") is not None:
                    for offset in (.036, .074):
                        guard()
                        remaining = released + offset - time.monotonic()
                        if remaining > 0:
                            time.sleep(remaining)
                        guard()
                        fresh = self.capture_fresh(latest, timeout=0)
                        if fresh is None:
                            continue
                        latest = fresh
                        preview.observe(fresh)
                        # Only a full positive read can upgrade an unknown
                        # after release. Disappearing text is ambiguous.
                        if preview.verdict() == "match":
                            verdict = "match"
                            late = True
                            break
                if verdict == "unknown" and frame.info.get("native_frame_id") is not None:
                    last_id = latest.info.get("native_frame_id")
                    if last_id is not None:
                        self._pending_preview = (preview, released, last_id)
                text = preview.history[-1] if preview.history else None
                self.last_preview_text = text
                print(f"Preview {verdict}: {text or '?'} / {target}"
                      + (" (late frame)" if late else ""), flush=True)
                if verdict != "match" and preview.history and os.getenv("WORDSCAPER_PREVIEW_DEBUG") == "1":
                    with suppress(OSError):
                        Path("diagnostics").mkdir(exist_ok=True)
                        latest.crop(preview.box).save("diagnostics/last_preview.png")
            # Begin polling sooner only with a readable full selection.
            # With a live stream and a complete selection the verifier
            # can poll immediately. Keep settling for slow and uncertain input.
            immediate = fast and verdict == "match" and frame.info.get("native_frame_id") is not None
            settle = 0 if immediate else ((.025 if verdict == "match" else .08) if fast else .18)
            time.sleep(max(0, settle-(time.monotonic()-released)) if preview else settle)
            return verdict


class Hotkeys:
    VK_ESCAPE = 0x1B
    VK_F12 = 0x7B

    def __init__(self):
        if not hasattr(ctypes, "windll"):
            raise RuntimeError("Native iPhone play controls currently require Windows.")
        self.get_key_state = ctypes.windll.user32.GetAsyncKeyState
        self.f12_was_down = bool(self.get_key_state(self.VK_F12) & 0x8000)

    def stopped(self):
        return bool(self.get_key_state(self.VK_ESCAPE) & 0x8000)

    def f12_pressed(self):
        down = bool(self.get_key_state(self.VK_F12) & 0x8000)
        pressed = down and not self.f12_was_down
        self.f12_was_down = down
        return pressed

    def wait_to_start(self, stop):
        print("Wordscaper ready. Keep Wordscapes open; F12 starts/resumes, Esc exits.", flush=True)
        while not stop.is_set():
            if self.stopped():
                return False
            if self.f12_pressed():
                return True
            time.sleep(0.02)
        return False

    def guard(self, stop):
        if stop.is_set() or self.stopped():
            raise StopRequested
        if self.f12_pressed():
            raise PauseRequested


class BufferedHotkeys(Hotkeys):
    """Keep one F12 edge across USB startup, OCR and other blocking work."""

    def __init__(self):
        super().__init__()
        self._done = threading.Event()
        self._escape = threading.Event()
        self._lock = threading.Lock()
        self._pending = False
        self._thread = threading.Thread(target=self._listen,name="Wordscaper controls",daemon=True)

    def _sample(self):
        if super().stopped():
            self._escape.set()
        if super().f12_pressed():
            with self._lock:
                if self._pending:
                    return
                self._pending = True
            print("F12 received. Request queued.",flush=True)

    def _listen(self):
        while not self._done.is_set():
            self._sample()
            self._done.wait(.01)

    def f12_pressed(self):
        with self._lock:
            pending,self._pending = self._pending,False
            return pending

    def stopped(self):
        return self._escape.is_set() or super().stopped()

    def __enter__(self):
        self._thread.start()
        print("F12 listener active. Press once to start after game verification.",flush=True)
        return self

    def __exit__(self,*exc):
        self._done.set()
        self._thread.join()


def native_tunnel_options(args, tunnel_class):
    """Keep USB defaults intact; Wi-Fi must be explicitly selected and paired."""
    options = {"serial": args.ios_udid, "remotepairing_fallback": False}
    if getattr(args, "ios_transport", "usb") == "wifi":
        if not args.ios_udid:
            raise ValueError("Wi-Fi requires --udid for the previously paired iPhone.")
        if "remotepairing" not in inspect.signature(tunnel_class).parameters:
            raise ValueError("Installed pymobiledevice3 does not support explicit RemotePairing; "
                             "run the Wi-Fi probe before changing your working USB installation.")
        options.update(remotepairing=True, autopair=False)
    return options


async def run_session(args):
    from pymobiledevice3.remote.userspace_tunnel import UserspaceRsdTunnel
    from pymobiledevice3.remote.core_device.screen_stream import ScreenStreamServer
    from pymobiledevice3.remote.core_device.hid_service import (
        IndigoHIDService,
        DIGITIZER_EVENT_START,
        DIGITIZER_EVENT_POSITION,
        DIGITIZER_EVENT_END,
    )
    import av  # noqa: F401 - fail early if the HEVC decoder is unavailable

    port = select_loopback_port(args.ios_port) if args.ios_port else None
    stop = threading.Event()
    Path("diagnostics").mkdir(parents=True, exist_ok=True)
    async with UserspaceRsdTunnel(**native_tunnel_options(args, UserspaceRsdTunnel)) as rsd:
        controls = getattr(args, "_answer_controls", None)
        startup = getattr(args, "startup", None)
        was_playing = getattr(args, "_perpetual_active", False)
        launch_requested = startup is not None and startup.needs_launch(was_playing)
        control = getattr(args, "_control", None)
        # Reconnecting answer-list play must never pull a different app
        # out of the foreground. The new worker verifies the live screen.
        verify_resume = was_playing and getattr(args,"_verify_resume",False)
        if verify_resume:
            launch_requested = False
        recovery_launch = bool(not verify_resume and control and was_playing and startup and control.launch)
        if control and was_playing:
            launch_requested = False
            control.launch = False
        launch_ok = False
        if launch_requested:
            from phonebotcore import launch_game
            print(f"AutoLaunch: opening {startup.target.name} without terminating it.", flush=True)
            try:
                await launch_game(rsd, startup.target)
                launch_ok = True
            except Exception as exc:
                # Do not send touch input on a guessed foreground app. A
                # manual fallback is still possible through the normal F12 gate.
                print(f"AutoLaunch: application launch failed ({exc}). Open "
                      f"{startup.target.name} manually; F12 starts play.", flush=True)
        # Allocate automatic ports just before the service starts, after USB setup.
        if port is None:
            port = select_loopback_port()
        print(f"Native mirror port: {port}" + (" (automatic)" if args.ios_port == 0 else ""), flush=True)
        reader = VideoReader(port, args.ios_width, latest_only=True)
        server = ScreenStreamServer(
            rsd, bind="127.0.0.1", http_port=port, audio_default_on=False
        )
        service = asyncio.create_task(server.serve())
        try:
            async with IndigoHIDService(rsd) as hid:
                native = NativeIOS(
                    reader,
                    hid,
                    asyncio.get_running_loop(),
                    (DIGITIZER_EVENT_START, DIGITIZER_EVENT_POSITION, DIGITIZER_EVENT_END),
                )
                reader.start()
                first = asyncio.create_task(asyncio.to_thread(reader.capture, 45))
                done, _ = await asyncio.wait({first, service}, return_when=asyncio.FIRST_COMPLETED)
                if service in done:
                    try:
                        await service
                    except Exception as exc:
                        raise NativeConnectionLost(f"Native screen service stopped during startup: {exc}") from exc
                    raise NativeConnectionLost("Native screen service stopped during startup.")
                try:
                    frame = await first
                except RuntimeError as exc:
                    raise NativeConnectionLost(str(exc)) from exc
                frame.save("diagnostics/last_native_frame.png")
                print(f"Native video ready: {frame.width}x{frame.height}.", flush=True)

                if recovery_launch:
                    # Re-evaluate after the five-second reconnect window. A
                    # switch to another app cancels the launch request.
                    from .supervisor import numbered_game, Phase
                    from phonebotcore import launch_game
                    keys = controls or Hotkeys()
                    current = await asyncio.to_thread(numbered_game,frame,args.tesseract_cmd,control)
                    if keys.stopped():
                        args._perpetual_active = False
                        return
                    if keys.f12_pressed():
                        args._perpetual_active = False
                        control.enter(Phase.PAUSED)
                    elif current:
                        try:
                            await launch_game(rsd,startup.target)
                            launch_ok = launch_requested = True
                        except Exception as exc:
                            print(f"Recovery launch failed ({exc}). Monitoring.",flush=True)
                            control.enter(Phase.WATCH)
                    else:
                        control.enter(Phase.WATCH)
                if launch_requested:
                    recognized = None
                    if launch_ok:
                        from phonebotcore import wait_for_game
                        from wordscaper.vision.startup import game_screen_ready
                        startup_keys = controls or Hotkeys()
                        print("AutoLaunch: waiting for a verified game screen.", flush=True)
                        last_checked = [frame]
                        def recognize_screen(image):
                            last_checked[0] = image
                            try:
                                return game_screen_ready(image,args.tesseract_cmd)
                            except ValueError:
                                # A partially rendered ring is a transient miss.
                                return None

                        verification = asyncio.create_task(asyncio.to_thread(
                            wait_for_game, frame, native.capture_fresh,
                            recognize_screen,
                            cancelled=lambda: stop.is_set() or startup_keys.stopped(),
                        ))
                        done, _ = await asyncio.wait({verification, service},
                                                     return_when=asyncio.FIRST_COMPLETED)
                        if service in done:
                            stop.set()
                            reader.stop.set()
                            with suppress(NativeConnectionLost):
                                await verification
                            raise NativeConnectionLost("Native screen service stopped during AutoLaunch.")
                        try:
                            recognized = await verification
                        except NativeConnectionLost:
                            raise
                        except Exception as exc:
                            print(f"AutoLaunch: screen verification failed ({exc}); "
                                  "automatic play disabled.", flush=True)
                        if startup_keys.stopped():
                            args._perpetual_active = False
                            return
                        if recognized:
                            print(f"AutoLaunch: verified {recognized}.", flush=True)
                        else:
                            if control:
                                control.failure("startup screen unconfirmed",last_checked[0])
                    args._perpetual_active = startup.finish_launch(bool(recognized), was_playing)
                    if controls is not None and not was_playing:
                        # Never carry an early start onto an unverified app.
                        # Autostart already consumes the initial start intent.
                        if not recognized or startup.pending_start:
                            controls.f12_pressed()
                    if not recognized and not recovery_launch:
                        print("AutoLaunch: game screen not confirmed. Leaving play in standby; "
                              "open Wordscapes and press F12 when ready.", flush=True)
                    if recovery_launch and not recognized:
                        control.enter(Phase.WATCH)
                        args._perpetual_active = True

                from .runner import run_interactive
                worker = asyncio.create_task(asyncio.to_thread(run_interactive, native, args, stop))
                done, _ = await asyncio.wait({worker, service}, return_when=asyncio.FIRST_COMPLETED)
                if service in done:
                    stop.set()
                    reader.stop.set()
                    await worker
                    try:
                        await service
                    except Exception as exc:
                        raise NativeConnectionLost(f"Native screen service stopped: {exc}") from exc
                    raise NativeConnectionLost("Native screen service stopped.")
                await worker
                if service.done():
                    try:
                        await service
                    except Exception as exc:
                        raise NativeConnectionLost(f"Native screen service stopped: {exc}") from exc
                    raise NativeConnectionLost("Native screen service stopped after the worker finished.")
        finally:
            stop.set()
            reader.stop.set()
            await _stop_video_service(service)
            await asyncio.to_thread(reader.close)


def run_native(args):
    if not getattr(args, "record_session", False):
        return _run_connections(args)
    from phonebotcore.lab.session import record_session
    # Keep the writer, archive and action counter alive across USB resets.
    with record_session(None, Path("lab-runs")/"ios-sessions",
                        max_frames=getattr(args,"record_frames",120)) as recording:
        args._launch_recording = recording
        try:
            return _run_connections(args)
        finally:
            del args._launch_recording


def _run_connections(args):
    if not getattr(args,"answer_list",False):
        return _connection_loop(args)
    with BufferedHotkeys() as controls:
        args._answer_controls = controls
        try:
            return _connection_loop(args)
        finally:
            del args._answer_controls


def _connection_loop(args):
    transport = getattr(args, "ios_transport", "usb")
    if transport == "wifi" and not args.ios_udid:
        raise SystemExit("Wi-Fi requires --udid for the previously paired iPhone.")
    print(f"Connecting to iPhone over {'paired Wi-Fi' if transport == 'wifi' else 'USB'}. "
          "Stop any other native mirror first.", flush=True)
    reconnecting = False
    control = None
    if (getattr(args,"legacy_play",True) is False and args.max_words == 0
            and not getattr(args,"geometry_first",False)):
        from .supervisor import Supervisor, History
        directory = Path("diagnostics")/"wordscaper"
        control = args._control = Supervisor(History(directory))
        folder = os.getenv("WORDSCAPER_REPORT_DIR")
        if folder and os.getenv("WORDSCAPER_FAILURE_REPORTS","1") != "0":
            from .failure_reports import FailureReports
            control.failures = FailureReports(folder,getattr(args,"tesseract_cmd",None))
            mode = "logs and cropped game images" if control.failures.images else "logs only"
            print(f"Failure reports enabled ({mode}) in {folder}",flush=True)
        print(f"Wordscaper Live: {(directory/'live.html').resolve()}",flush=True)
    try:
        while True:
            try:
                asyncio.run(run_session(args))
                return
            except Exception as exc:
                # In perpetual mode, recover a dropped USB/tunnel stream even
                # if the user had paused with F12. Once reconnecting, retry
                # transient tunnel/setup failures too, without auto-resuming.
                if args.max_words != 0 or (
                    not reconnecting
                    and not getattr(args, "_perpetual_active", False)
                    and not isinstance(exc, NativeConnectionLost)
                ):
                    raise SystemExit(
                        "Native iPhone setup failed: " + str(exc) + "\\n"
                        "Check that the iPhone is unlocked, trusted by Windows, in Developer Mode, "
                        "and paired. See README.md > Native iPhone mode."
                    ) from exc
                # Windows can abort the asyncio socket callback directly,
                # before the screen service wraps it as NativeConnectionLost.
                active_list = bool(getattr(args,"answer_list",False) and
                                   getattr(args,"_perpetual_active",False))
                if (not reconnecting and not isinstance(exc, NativeConnectionLost)
                        and not (active_list and isinstance(exc,(asyncio.InvalidStateError,ConnectionError)))):
                    raise
                reconnecting = True
                args._verify_resume = active_list
                recording = getattr(args,"_launch_recording",None)
                if recording is not None:
                    import traceback
                    recording.recorder.event("reconnect",exception_type=type(exc).__name__,
                                             traceback=traceback.format_exc())
                if control:
                    control.log("reconnect",type(exc).__name__)
                    control.failure("native reconnect",error_type=type(exc).__name__)
                print(
                    f"Native session interrupted: {exc}. Reconnecting in 5s "
                    "(play state preserved; F12 resumes if paused; Esc exits).",
                    flush=True,
                )
                hotkeys = getattr(args,"_answer_controls",None) or Hotkeys()
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    if getattr(args,"_perpetual_active",False) and hotkeys.f12_pressed():
                        args._perpetual_active = args._verify_resume = False
                        if control:
                            control.launch = False
                        print("Paused during reconnect. F12 resumes.",flush=True)
                    if hotkeys.stopped():
                        args._perpetual_active = False
                        return
                    time.sleep(.1)
    except KeyboardInterrupt:
        print("Wordscaper native iPhone session stopped.", flush=True)
    finally:
        if control:
            from .supervisor import Phase
            control.enter(Phase.STOP)
            control.history.close()
            if control.failures is not None:
                control.failures.close()
