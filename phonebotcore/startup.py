"""App launch and one-shot start policy, independent of any puzzle solver."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import time


@dataclass(frozen=True)
class GameTarget:
    name: str
    bundle_id: str


@dataclass
class AutoLaunch:
    """One controller per invocation, retained across transport reconnects."""
    target: GameTarget
    autostart: bool = False
    initial: bool = True
    pending_start: bool = False

    def needs_launch(self, was_playing: bool) -> bool:
        # Never pull an unrelated app to the foreground when reconnecting
        # a bot the user explicitly paused.
        return self.initial or was_playing or self.pending_start

    def finish_launch(self, ready: bool, was_playing: bool) -> bool:
        """Return whether an already-running perpetual solver may resume."""
        self.pending_start = bool(ready and not was_playing
                                  and (self.pending_start or (self.initial and self.autostart)))
        self.initial = False
        return bool(ready and was_playing)

    def consume_start(self) -> bool:
        """Autostart once, not again after pause or a finite run."""
        result = self.pending_start
        self.pending_start = False
        return result


async def launch_game(rsd, target: GameTarget, *, timeout=20, service_factory=None):
    """Use the connected device's app service, never terminate an existing game."""
    if service_factory is None:
        from pymobiledevice3.remote.core_device.app_service import AppServiceService
        service_factory = AppServiceService

    async def request():
        async with service_factory(rsd) as service:
            # pymobiledevice3 defaults to killing an existing app. Preserve its
            # current progress and use only non-destructive launch semantics.
            return await service.launch_application(target.bundle_id, kill_existing=False)

    return await asyncio.wait_for(request(), timeout=timeout)


def wait_for_game(initial_frame, capture_fresh, recognize, *, cancelled=lambda: False, timeout=25):
    """Wait for game-specific positive screen evidence, without sending input.

    The recognition callback returns a screen label or None. A timeout or
    cancellation never grants permission for automatic play.
    """
    deadline = time.monotonic() + timeout
    frame = initial_frame
    changed = True
    while not cancelled() and time.monotonic() < deadline:
        if changed:
            result = recognize(frame)
            if result and not cancelled() and time.monotonic() <= deadline:
                return result
        remaining = deadline - time.monotonic()
        if remaining <= 0 or cancelled():
            break
        latest = capture_fresh(frame, timeout=min(.5, remaining))
        changed = latest is not None
        if changed:
            frame = latest
        else:
            # Do not run OCR again on the previous, unchanged frame.
            time.sleep(min(.05, max(0, deadline-time.monotonic())))
    return None
