from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from wordscaper.device.native_ios import Hotkeys, NativeIOS, NativeConnectionLost, PauseRequested, StopRequested
from wordscaper.solver.lexicon import Lexicon
from wordscaper.vision.analyze import analyze_image

DIAGNOSTICS = Path("diagnostics")


def build_wheel_path(word: str, wheel) -> list[tuple[int, int]]:
    """Assign each character to a distinct wheel glyph, including duplicates."""
    word = word.upper()
    inventory = Counter(item.letter for item in wheel)
    if Counter(word) - inventory:
        raise ValueError(f"{word} cannot be formed from the detected wheel letters.")

    best_cost = math.inf
    best_path = None

    def search(position, used, path, cost):
        nonlocal best_cost, best_path
        if cost >= best_cost:
            return
        if position == len(word):
            best_cost, best_path = cost, list(path)
            return
        previous = wheel[path[-1]].center if path else None
        choices = [
            index for index, item in enumerate(wheel)
            if index not in used and item.letter == word[position]
        ]
        if previous is not None:
            choices.sort(key=lambda index: math.dist(previous, wheel[index].center))
        for index in choices:
            next_cost = cost + (math.dist(previous, wheel[index].center) if previous else 0)
            used.add(index)
            path.append(index)
            search(position + 1, used, path, next_cost)
            path.pop()
            used.remove(index)

    search(0, set(), [], 0.0)
    if best_path is None:
        raise ValueError(f"Could not assign distinct wheel positions for {word}.")
    return [wheel[index].center for index in best_path]


def _green_tile_fraction(image, tile) -> float:
    px = max(4, round(tile.width * 0.12))
    py = max(4, round(tile.height * 0.12))
    patch = image[
        tile.y + py:tile.y + tile.height - py,
        tile.x + px:tile.x + tile.width - px,
    ]
    if patch.size == 0:
        return 0.0
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    green = (
        (hue >= 45) & (hue <= 80)
        & (saturation >= 150) & (value >= 140)
    )
    return float(np.mean(green))


def verify_slot_changed(before_bgr, after_bgr, layout, slot) -> dict:
    """Require a majority of previously empty cells to visibly become green."""
    expected = [
        cell for cell in slot.cells
        if not layout.tiles[cell].filled
    ]
    if not expected:
        expected = list(slot.cells)

    fractions = []
    deltas = []
    changed_cells = 0
    green_cells_changed = 0
    for cell in expected:
        tile = layout.tiles[cell]
        px = max(4, round(tile.width * 0.19))
        py = max(4, round(tile.height * 0.19))
        x0, x1 = tile.x + px, tile.x + tile.width - px
        y0, y1 = tile.y + py, tile.y + tile.height - py
        before = cv2.cvtColor(before_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        after = cv2.cvtColor(after_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        if before.shape != after.shape or before.size == 0:
            continue
        diff = cv2.absdiff(before, after)
        fraction = float(np.mean(diff > 24))
        delta = float(np.mean(diff))
        fractions.append(fraction)
        deltas.append(delta)

        before_green = _green_tile_fraction(before_bgr, tile)
        after_green = _green_tile_fraction(after_bgr, tile)
        green_transition = (
            after_green >= 0.45
            and after_green - before_green >= 0.25
        )
        if green_transition:
            green_cells_changed += 1
        if green_transition or (fraction >= 0.018 and delta >= 2.0):
            changed_cells += 1

    average_fraction = float(np.mean(fractions)) if fractions else 0.0
    average_delta = float(np.mean(deltas)) if deltas else 0.0
    required_cells = max(1, math.ceil(len(expected) * 0.60))
    return {
        "accepted": (
            changed_cells >= required_cells
            and average_fraction >= 0.012
            and average_delta >= 1.5
        ),
        "changed_cells": changed_cells,
        "green_cells_changed": green_cells_changed,
        "required_cells": required_cells,
        "slot_cells": len(slot.cells),
        "expected_new_cells": len(expected),
        "average_changed_fraction": round(average_fraction, 4),
        "average_pixel_delta": round(average_delta, 2),
    }



def wait_for_slot_confirmation(
    native: NativeIOS,
    before,
    before_bgr: np.ndarray,
    layout,
    slot,
    *,
    timeout: float = 2.5,
    poll_interval: float = 0.12,
):
    """Wait for the crossword animation to finish before judging a swipe.

    Wordscapes briefly displays a green word capsule while the crossword tiles
    are still animating. Capture successive native frames and stop as soon as
    the expected cells visibly turn green, or return the last frame at timeout.
    """
    deadline = time.monotonic() + max(0.0, timeout)
    latest = before
    verification = verify_slot_changed(
        before_bgr, pil_to_bgr(latest), layout, slot
    )
    while not verification["accepted"] and time.monotonic() < deadline:
        remaining = max(0.05, deadline - time.monotonic())
        fresh = native.capture_fresh(
            latest, timeout=min(0.55, remaining)
        )
        if fresh is None:
            time.sleep(min(poll_interval, max(0.0, deadline - time.monotonic())))
            continue
        latest = fresh
        verification = verify_slot_changed(
            before_bgr, pil_to_bgr(latest), layout, slot
        )
        if not verification["accepted"]:
            time.sleep(min(poll_interval, max(0.0, deadline - time.monotonic())))
    return latest, verification


def consensus_assignments(solutions):
    if not solutions:
        return {}
    first = solutions[0]
    return {
        slot_id: word for slot_id, word in first.items()
        if all(solution.get(slot_id) == word for solution in solutions)
    }


def unresolved_slot_patterns(layout, resolved_slot_ids=()):
    """Return unfilled crossword slots that have not been safely resolved."""
    resolved = set(resolved_slot_ids)
    unresolved = {}
    for slot in layout.slots:
        if slot.slot_id in resolved:
            continue
        if not any(not layout.tiles[cell].filled for cell in slot.cells):
            continue
        unresolved[slot.slot_id] = "".join(
            layout.tiles[cell].letter or "_" for cell in slot.cells
        )
    return unresolved


def pil_to_bgr(frame):
    return cv2.cvtColor(np.asarray(frame.convert("RGB")), cv2.COLOR_RGB2BGR)



def save_swipe_path(image, word: str, points, output: Path) -> None:
    """Save the exact wheel touch route over the captured frame for debugging."""
    canvas = image.copy()
    for index, ((x, y), letter) in enumerate(zip(points, word.upper())):
        point = (int(x), int(y))
        if index:
            previous = tuple(map(int, points[index - 1]))
            cv2.line(canvas, previous, point, (255, 180, 0), 5, cv2.LINE_AA)
        cv2.circle(canvas, point, 24, (0, 80, 255), 3, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"{index + 1}:{letter}",
            (point[0] + 16, point[1] - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            3,
            cv2.LINE_AA,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), canvas)


def run_interactive(native: NativeIOS, args, stop) -> None:
    hotkeys = Hotkeys()
    dictionary_path = Path(args.dictionary)
    if not dictionary_path.exists():
        raise FileNotFoundError(
            f"Dictionary not found: {dictionary_path}. Run scripts/get_dictionary.py first."
        )
    lexicon = Lexicon.from_file(dictionary_path)
    print(f"Loaded {len(lexicon.words):,} dictionary words from {dictionary_path}.", flush=True)

    active_signature = None
    verified_slots = set()
    while not stop.is_set():
        if not hotkeys.wait_to_start(stop):
            return
        try:
            print("F12 received; capturing and analyzing the current board...", flush=True)
            capture_started = time.perf_counter()
            frame = native.capture()
            capture_seconds = time.perf_counter() - capture_started
            DIAGNOSTICS.mkdir(parents=True, exist_ok=True)
            current_path = DIAGNOSTICS / "current.png"
            frame.save(current_path)
            report, layout, wheel = analyze_image(
                pil_to_bgr(frame),
                dictionary_path,
                max_solutions=args.max_solutions,
                tesseract_cmd=args.tesseract_cmd,
                debug_image=DIAGNOSTICS / "last_detection.png",
                lexicon=lexicon,
            )
            timings = report.get("timings", {})
            print(
                "Startup timing: frame "
                f"{capture_seconds:.2f}s | grid {timings.get('grid', 0):.2f}s | "
                f"fixed letters {timings.get('fixed_letters', 0):.2f}s | "
                f"wheel {timings.get('wheel', 0):.2f}s | "
                f"solver {timings.get('solver', 0):.2f}s | "
                f"level {timings.get('level', 0):.2f}s | "
                f"total analysis {timings.get('total', 0):.2f}s.",
                flush=True,
            )
            print(
                f"Level {report['level'] if report['level'] is not None else '?'} | "
                f"wheel {' '.join(report['letters'])} | {layout.occupied_count} tiles | "
                + ", ".join(f"{slot.slot_id}:{slot.length}" for slot in layout.slots),
                flush=True,
            )
            known_tiles = [
                tile for tile in layout.tiles.values() if tile.letter
            ]
            if known_tiles:
                recognized = " ".join(tile.letter or "?" for tile in sorted(
                    known_tiles, key=lambda item: (item.cell.row, item.cell.col)
                ))
                green_count = sum(tile.filled for tile in known_tiles)
                print(
                    f"Known tile letters {len(known_tiles)} "
                    f"({green_count} completed) | {recognized}.",
                    flush=True,
                )
            if not report["solutions"]:
                print("No complete crossword solution. " + " | ".join(report["contradictions"]), flush=True)
                continue

            signature = (
                report.get("level"),
                report["letters"],
                tuple(
                    (tile["row"], tile["col"], tile.get("filled", False), tile.get("letter"))
                    for tile in report["grid"]["tiles"]
                ),
            )
            if signature != active_signature:
                active_signature = signature
                verified_slots.clear()

            exhaustive = report.get("solutions_exhaustive", True)
            assignments = consensus_assignments(report["solutions"])
            if len(report["solutions"]) > 1:
                count_prefix = "" if exhaustive else "At least "
                cap_note = "" if exhaustive else " (search cap reached)"
                print(
                    f"{count_prefix}{len(report['solutions'])} possible fills{cap_note}.",
                    flush=True,
                )
            if not exhaustive:
                print(
                    "The solution search was capped. Partial consensus is not safe "
                    "to swipe; no new word will be submitted.",
                    flush=True,
                )
                unresolved = unresolved_slot_patterns(
                    layout, resolved_slot_ids=verified_slots
                )
                if unresolved:
                    print(
                        "Unresolved entries: "
                        + ", ".join(f"{slot_id} ({pattern})" for slot_id, pattern in unresolved.items())
                        + ". Not advancing.",
                        flush=True,
                    )
                continue

            if not assignments:
                print("Ambiguous dictionary result. No speculative swipe will be sent.", flush=True)
                unresolved = unresolved_slot_patterns(layout, resolved_slot_ids=verified_slots)
                if unresolved:
                    print(
                        "Unresolved entries: "
                        + ", ".join(f"{slot_id} ({pattern})" for slot_id, pattern in unresolved.items())
                        + ". Not advancing.",
                        flush=True,
                    )
                continue

            if len(report["solutions"]) > 1:
                print(
                    f"{len(assignments)} word(s) agree across every explored solution.",
                    flush=True,
                )
            slots_by_id = {slot.slot_id: slot for slot in layout.slots}
            ordered = sorted(assignments.items(), key=lambda item: (-slots_by_id[item[0]].length, item[0]))
            pending = [
                (slot_id, word)
                for slot_id, word in ordered
                if slot_id not in verified_slots
                and not all(layout.tiles[cell].filled for cell in slots_by_id[slot_id].cells)
            ]
            prefilled = [
                slot_id for slot_id, _ in ordered
                if all(layout.tiles[cell].filled for cell in slots_by_id[slot_id].cells)
            ]
            if prefilled:
                print(
                    "Already-filled words detected; skipping swipes for "
                    + ", ".join(prefilled) + ".",
                    flush=True,
                )
            if not pending:
                unresolved = unresolved_slot_patterns(
                    layout,
                    resolved_slot_ids=set(assignments) | verified_slots,
                )
                if unresolved:
                    print(
                        "Unresolved entries remain: "
                        + ", ".join(f"{slot_id} ({pattern})" for slot_id, pattern in unresolved.items())
                        + ". No safe swipe is available; not advancing.",
                        flush=True,
                    )
                else:
                    print(
                        "All detected crossword entries are filled or visually confirmed. "
                        "Advance to the next level, then press F12.",
                        flush=True,
                    )
                continue

            submitted = 0
            for slot_id, word in pending:
                hotkeys.guard(stop)
                slot = slots_by_id[slot_id]
                before = native.capture()
                before_bgr = pil_to_bgr(before)
                path = build_wheel_path(word, wheel)
                route = " -> ".join(
                    f"{letter}@({point[0]},{point[1]})"
                    for letter, point in zip(word, path)
                )
                print(f"Submitting {word} ({slot.direction}, {slot.length} letters).", flush=True)
                print(f"Wheel route: {route}.", flush=True)
                save_swipe_path(
                    before_bgr, word, path, DIAGNOSTICS / "last_swipe_path.png"
                )
                native.swipe_points(before, path, guard=lambda: hotkeys.guard(stop))

                after, verification = wait_for_slot_confirmation(
                    native,
                    before,
                    before_bgr,
                    layout,
                    slot,
                    timeout=2.5,
                )
                (DIAGNOSTICS / "last_verification.json").write_text(
                    json.dumps({"word": word, "slot": slot_id, **verification}, indent=2),
                    encoding="utf-8",
                )
                if not verification["accepted"]:
                    before.save(DIAGNOSTICS / "last_unverified_before.png")
                    after.save(DIAGNOSTICS / "last_unverified_after.png")
                    print(
                        f"{word} was not visually confirmed ({verification}). "
                        "Paused to avoid sending more words; inspect diagnostics/.",
                        flush=True,
                    )
                    break

                verified_slots.add(slot_id)
                submitted += 1
                print(
                    f"Confirmed {word}: {verification['changed_cells']}/{verification['slot_cells']} "
                    "crossword cells changed.",
                    flush=True,
                )
                if args.max_words > 0 and submitted >= args.max_words:
                    print(f"Test limit reached ({args.max_words} confirmed word(s)). Press F12 to continue.", flush=True)
                    break

            remaining = [
                slot_id for slot_id, _ in ordered
                if slot_id not in verified_slots
                and not all(layout.tiles[cell].filled for cell in slots_by_id[slot_id].cells)
            ]
            unresolved = unresolved_slot_patterns(
                layout,
                resolved_slot_ids=set(assignments) | verified_slots,
            )
            if remaining:
                print(
                    "Still unverified: " + ", ".join(remaining)
                    + ". Press F12 to retry/rescan.",
                    flush=True,
                )
            if unresolved:
                print(
                    "Still ambiguous: "
                    + ", ".join(f"{slot_id} ({pattern})" for slot_id, pattern in unresolved.items())
                    + ". Not advancing.",
                    flush=True,
                )
            if not remaining and not unresolved:
                print(
                    "All detected crossword entries are filled or visually confirmed. "
                    "Advance manually, then press F12.",
                    flush=True,
                )

        except PauseRequested:
            print("Paused. Any held touch was released. Press F12 to resume or Esc to exit.", flush=True)
        except StopRequested:
            print("Stopped. Any held touch was released.", flush=True)
            return
        except NativeConnectionLost:
            raise
        except Exception as exc:
            print(f"Puzzle analysis stopped safely: {exc}", flush=True)
            DIAGNOSTICS.mkdir(parents=True, exist_ok=True)
            try:
                native.capture().save(DIAGNOSTICS / "last_analysis_error.png")
            except Exception:
                pass
            print("Inspect diagnostics/, correct the issue, then press F12 to retry.", flush=True)
