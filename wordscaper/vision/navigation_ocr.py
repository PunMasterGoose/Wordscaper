"""Bounded OCR memoization for exact navigation inputs, never tap coordinates."""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import io
import os
import subprocess
import time
from threading import Lock
from PIL import Image

from wordscaper.vision.navigation_diagnostics import navigation_phase, note_ocr

_CACHE_LIMIT = 96
_CACHE_SECONDS = 15.0
_cache = OrderedDict()
_lock = Lock()


def read_navigation_ocr(cmd, image_bytes, *, psm, tsv=False, timeout=3, whitelist=None, count=None):
    # Hash the actual bytes sent to Tesseract, not a whole-screen similarity
    # heuristic. A changed digit, label, or position in TSV requires new OCR.
    key = (str(cmd), psm, tsv, whitelist, hashlib.sha256(image_bytes).digest())
    count = count or note_ocr
    now = time.monotonic()
    with _lock:
        if key in _cache:
            saved, value = _cache.pop(key)
            if now-saved <= (90 if tsv else _CACHE_SECONDS):
                _cache[key] = (saved, value)
                count(cached=True)
                return value
    count(cached=False)
    args = [cmd, "stdin", "stdout", "--psm", str(psm)]
    if whitelist is not None:
        args.extend(("-c", "tessedit_char_whitelist=" + whitelist))
    if tsv:
        args.append("tsv")
    env = os.environ.copy()
    # Startup and thread orchestration dominate tiny label images. Avoid
    # competing with video decode and vision on every subprocess.
    env.setdefault("OMP_THREAD_LIMIT", "1")
    try:
        with navigation_phase("OCR full screen" if tsv else f"OCR label (psm {psm})"):
            value = subprocess.run(args, input=image_bytes, capture_output=True,
                                   timeout=timeout, check=True, env=env).stdout
    except (OSError, subprocess.SubprocessError):
        return None  # transient failures must remain retryable
    with _lock:
        _cache[key] = (time.monotonic(), value)
        while len(_cache) > _CACHE_LIMIT:
            _cache.popitem(last=False)
    return value


def read_navigation_pixels(cmd, pixels, *, psm, whitelist=None):
    """Match pytesseract's image encoding while adding the same OCR deadline."""
    data = io.BytesIO()
    Image.fromarray(pixels).save(data, format="PNG")
    value = read_navigation_ocr(cmd, data.getvalue(), psm=psm, whitelist=whitelist)
    return value.decode("utf-8", "replace") if value is not None else ""
