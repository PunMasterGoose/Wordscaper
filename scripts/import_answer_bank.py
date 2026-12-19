"""Extend the offline catalog with publicly listed answer words, not game artwork/layouts.

Run from the repository root: py scripts/import_answer_bank.py --through 5000
The existing catalog and verified entries are preserved, and partial progress is
checkpointed in a separate file so interruption or failed requests cannot damage it.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

SOURCE = "https://wordscapesanswer.com/level-{level}/"
DEFAULT_BANK = Path(__file__).resolve().parents[1] / "data" / "wordscapes_answers.json"


class AnswerPage(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.copy = None
        self.wheel = None
        self.count = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        classes = (a.get("class") or "").split()
        if "pan-letters" in classes:
            self.wheel = (a.get("aria-label") or "").removeprefix("Pan Letters:").strip()
        if "xw__cell" in classes:
            self.count += 1
        if tag == "button" and "data-copy-json" in a:
            self.copy = json.loads(a["data-copy-json"])


def parse_level(html: str, level: int) -> list:
    page = AnswerPage()
    page.feed(html)
    if not page.copy or not page.wheel:
        raise ValueError("Page has no recognized answer list or wheel")
    title, _, body = page.copy.partition("\n")
    m = re.fullmatch(r"Wordscapes Level ([\d,]+) Answers \| (.+?) \| .+", title)
    if not m or int(m[1].replace(",", "")) != level:
        raise ValueError("Mismatched level title")
    wheel = "".join(sorted(page.wheel.split()))
    if not re.fullmatch(r"[A-Z]{3,7}", wheel):
        raise ValueError("Invalid wheel")
    main = body.partition("\nAnswers\n")[2].partition("\n\nBonus words")[0].strip()
    answers = []
    for line in main.splitlines():
        group = re.fullmatch(r"(\d+) letters?: ([A-Z, ]+)", line)
        if not group:
            raise ValueError(f"Unexpected answer line: {line[:50]!r}")
        words = group[2].split(", ")
        if any(len(word) != int(group[1]) for word in words):
            raise ValueError("Answer length mismatch")
        answers.extend(words)
    if not answers or len(set(answers)) != len(answers):
        raise ValueError("Empty or duplicate answer list")
    available = Counter(wheel)
    if any(Counter(word) - available for word in answers):
        raise ValueError("Answer cannot be made from the wheel")
    if not max(map(len, answers)) <= page.count <= sum(map(len, answers)):
        raise ValueError("Invalid occupied tile count")
    return [level, m[2], wheel, page.count, " ".join(answers)]


def atomic_write(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    if isinstance(data, dict) and "catalog" in data:
        # One compact record per line allows small, reviewable git diffs.
        header = {k:v for k,v in data.items() if k != "catalog"}
        encode = lambda value: json.dumps(value, ensure_ascii=False, separators=(",",":"))
        text = encode(header)[:-1] + ',"catalog":[\n' + ',\n'.join(
            encode(row) for row in data["catalog"]) + '\n]}\n'
    else:
        text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))+"\n"
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def run(bank, through, workers, rate, *, start=1, verify_counts=False):
    payload = json.loads(bank.read_text(encoding="utf-8"))
    if payload.get("catalog_fields") != ["level","pack","wheel","tile_count","answers"]:
        raise ValueError("Unrecognized catalog schema")
    detailed = {int(p["level"]) for p in payload["puzzles"]}
    original_rows = {row[0]:row for row in payload["catalog"]}
    original = detailed | original_rows.keys()
    unknown = {n for n,row in original_rows.items() if row[3] is None}
    target = set(range(start, through+1))
    want = (target-original) | ((target & unknown) if verify_counts else set())
    checkpoint = bank.with_suffix(".import.json")
    rows = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else []
    # Checkpoint rows with a verified tile count may upgrade a word-list-only
    # entry but must never replace a hand-verified or counted original.
    pending_rows = {r[0]:r for r in rows if r[0] not in detailed
                    and (r[0] not in original_rows or r[0] in unknown)}
    missing = sorted(want - pending_rows.keys())
    print(f"{len(original)} existing levels; {len(pending_rows)} checkpointed; {len(missing)} to fetch.", flush=True)
    lock = threading.Lock()
    next_request = 0.0
    stop = threading.Event()

    def fetch(level):
        nonlocal next_request
        for attempt in range(3):
            if stop.is_set():
                raise RuntimeError("Import stopped")
            with lock:
                delay = max(0, next_request - time.monotonic())
                if delay:
                    time.sleep(delay)
                next_request = time.monotonic() + 1 / rate
            try:
                req = Request(SOURCE.format(level=level), headers={"User-Agent": "Wordscaper answer catalog importer/1.0"})
                with urlopen(req, timeout=25) as response:
                    html = response.read().decode("utf-8")
                return parse_level(html, level)
            except HTTPError as exc:
                if exc.code in (403, 429):
                    stop.set()
                    raise RuntimeError(f"Server declined requests ({exc.code}); stopping import") from exc
                if exc.code == 404:
                    raise
                if attempt == 2:
                    raise
            except (OSError, ValueError):
                if attempt == 2:
                    raise
            time.sleep(2 ** attempt)

    failures = []
    completed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch, level):level for level in missing}
        try:
            for future in as_completed(futures):
                level = futures[future]
                try:
                    row = future.result()
                except Exception as exc:
                    failures.append(level)
                    print(f"Level {level}: {exc}", flush=True)
                    if stop.is_set():
                        for f in futures:
                            f.cancel()
                        break
                else:
                    pending_rows[level] = row
                    completed += 1
                    if completed % 25 == 0:
                        atomic_write(checkpoint, list(pending_rows.values()))
                        print(f"Fetched {completed}/{len(missing)} new levels.", flush=True)
        except KeyboardInterrupt:
            stop.set()
            for f in futures:
                f.cancel()
            print("Interrupted; saving fetched levels.", flush=True)
        finally:
            atomic_write(checkpoint, list(pending_rows.values()))
    # Preserve every original row and the hand-verified detailed entries.
    payload["catalog"] = sorted({**original_rows, **pending_rows}.values(), key=lambda r:r[0])
    atomic_write(bank, payload)
    checkpoint.unlink(missing_ok=True)
    absent = sorted(target - original - pending_rows.keys())
    unverified = sorted(want - pending_rows.keys())
    print(f"Saved {len(pending_rows)} new or upgraded entries. "
          f"{len(target)-len(absent)}/{len(target)} target levels present.", flush=True)
    if unverified:
        print(f"{len(unverified)} requested fetches remain; run the same command to resume.", flush=True)
    return bool(unverified)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK)
    parser.add_argument("--through", type=int, default=5000)
    parser.add_argument("--from-level", type=int, default=1)
    parser.add_argument("--verify-counts", action="store_true",
                        help="Refresh word-list-only rows with individual published tile counts")
    parser.add_argument("--workers", type=int, default=6, choices=range(1,9))
    parser.add_argument("--rate", type=float, default=3.0)
    args = parser.parse_args()
    if not 1 <= args.from_level <= args.through <= 6000 or not 0 < args.rate <= 4:
        parser.error("through must be 1–6000; rate must be in (0,4]")
    raise SystemExit(run(args.bank, args.through, args.workers, args.rate,
                         start=args.from_level, verify_counts=args.verify_counts))
