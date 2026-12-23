"""Lazy, frame-local vision evidence.

Create one observation per capture. Never transfer it across a tap, swipe,
or fresh capture: a negative observation is as valuable as a positive one,
but only for the pixels that produced it.
"""
from dataclasses import dataclass, field
from time import perf_counter

from wordscaper.vision.navigation_diagnostics import navigation_phase


@dataclass
class FrameObservation:
    frame: object
    convert: object
    _values: dict = field(default_factory=dict, init=False, repr=False)
    _errors: dict = field(default_factory=dict, init=False, repr=False)
    timings: dict = field(default_factory=dict, init=False)
    hits: int = field(default=0, init=False)

    def read(self, key, compute):
        if key in self._values:
            self.hits += 1
            return self._values[key]
        if key in self._errors:
            self.hits += 1
            raise self._errors[key]
        start = perf_counter()
        try:
            with navigation_phase("screen " + str(key)):
                value = compute()
            self._values[key] = value
            return value
        except ValueError as exc:
            # A failed grid/recognition on the same immutable pixels should
            # not launch the same detector again during a solver handoff.
            self._errors[key] = exc
            raise
        finally:
            self.timings[key] = perf_counter()-start

    @property
    def image(self):
        return self.read("bgr", lambda: self.convert(self.frame))

    def accepts(self, frame):
        return frame is self.frame
