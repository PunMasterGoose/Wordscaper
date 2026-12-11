#!/usr/bin/env python3
"""Download the public-domain ENABLE word list used by the offline solver."""
from __future__ import annotations

from pathlib import Path
from urllib.request import Request, urlopen
import hashlib
import sys

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "data" / "enable1.txt"
SOURCE = "https://raw.githubusercontent.com/dolph/dictionary/master/enable1.txt"


def main() -> int:
    request = Request(SOURCE, headers={"User-Agent": "Wordscaper/0.1 dictionary-fetcher"})
    try:
        with urlopen(request, timeout=45) as response:
            data = response.read()
    except Exception as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1
    text = data.decode("utf-8-sig")
    words = [line.strip().lower() for line in text.splitlines() if line.strip()]
    if len(words) < 100_000:
        print(f"Refusing suspiciously small word list ({len(words)} entries).", file=sys.stderr)
        return 2
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text("\n".join(words) + "\n", encoding="utf-8")
    print(f"Saved {len(words):,} words to {DESTINATION}")
    print(f"SHA-256: {hashlib.sha256(DESTINATION.read_bytes()).hexdigest()}")
    print("Source: ENABLE word list by M. Cooper and Alan Beale; public-domain dedication.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
