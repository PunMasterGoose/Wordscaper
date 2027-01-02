from __future__ import annotations

import json
import math
import re
import time
import traceback
from collections import Counter
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from wordscaper.device.native_ios import Hotkeys, NativeIOS, PreviewCheck, NativeConnectionLost, PauseRequested, StopRequested
from wordscaper.solver.lexicon import Lexicon
from wordscaper.device.reliability import Session, supplements
from wordscaper.device.supervisor import Phase, EntranceBlocked, consensus, numbered_game, ConflictingBoard
from wordscaper.device.red_play import try_last_unseen, recover_colored_catalog
from wordscaper.vision.red_crossword import white_board_hint
from wordscaper.solver.answer_bank import IndexedAnswerBank
from wordscaper.solver.answer_bank import completed_slot_words, load_answer_bank, catalog_frequencies, entries_for_wheel, entries_for_level
from wordscaper.vision.analyze import analyze_image, _green_face
from wordscaper.vision.observation import FrameObservation
from wordscaper.vision.navigation_diagnostics import (capture_navigation, monitor_navigation, trace_navigation)
from wordscaper.vision.grid import detect_grid
from wordscaper.vision.level import detect_level
from wordscaper.vision.level_button import (detect_level_button, LevelScreenProbe,
                                           level_screen_geometry_hint, home_landmarks)
from wordscaper.vision.popups import (clear_popups, detect_circled_close, PopupRetryState,
                                     prize_dash_panel, detect_prize_dash,
                                     detect_star_rush_timeout)
from wordscaper.vision.tesseract import resolve_tesseract_cmd
from wordscaper.vision.results import collect_completion
from wordscaper.vision.navigation_ocr import read_navigation_pixels
from wordscaper.vision.wheel import _slot_boxes, detect_wheel_letters, WheelReadCache, NoPlayableWheel, valid_wheel_ring
from wordscaper.device.numbered_queue import NumberedQueue
from wordscaper.device.bank_first import (BankFirstState, VerifiedBoardWords, play_bank_first,
                                           same_identity, bank_navigation_ready, board_anchors,
                                           exact_catalog_entry)
from wordscaper.device.wheel_recovery import WheelRecoveryState, play_wheel_recovery, recheck_recovery_wheel, verify_catalog_recovery_wheel
from wordscaper.vision.special import (
    DropSession, word_drop_count, word_drop_entry, valid_drop_wheel, drop_candidates, read_drop_wheel,
    special_screen_hints, should_probe_word_drop, drop_wheel_matches,
)

from wordscaper.vision.red_crossword import red_layout, red_boxes, red_timer, red_filled, star_rush_badge_hint
from wordscaper.device.red_play import RedPlayState, play_red_crossword, catalog_resume_snapshot, catalog_resume_hint, catalog_light_bootstrap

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


def wait_for_any_slot_confirmation(
    native: NativeIOS,
    before,
    before_bgr: np.ndarray,
    layout,
    slots,
    *,
    timeout: float = 5.0,
    poll_interval: float = 0.12,
    guard=lambda: None,
    selection=None,
):
    """Poll cheap tile checks; do not spend the deadline rediscovering the grid.

    Missing contours are not proof of a completed word. Require the expected
    previously empty cells to become green in the same candidate slot.
    A newly revealed event gets routed back to the red solver separately.
    """
    deadline = time.monotonic() + max(0.0, timeout)
    latest = before

    def check(frame):
        image = pil_to_bgr(frame)
        checks = {
            slot.slot_id: verify_slot_changed(before_bgr, image, layout, slot)
            for slot in slots
        }
        matched = [
            slot_id for slot_id, result in checks.items()
            if result["green_cells_changed"] >= result["expected_new_cells"]
            and result["expected_new_cells"] > 0
        ]
        return {
            "accepted": bool(matched),
            "mode": "green-fill" if matched else None,
            "matched_slot_ids": matched,
            "checks": checks,
        }

    # A blank timer board can look like a regular level until its
    # first answer fills. Test only previously empty target positions.
    candidates = {c:layout.tiles[c] for slot in slots for c in slot.cells
                  if not layout.tiles[c].filled}
    possible_red = {c:t for c,t in candidates.items() if not red_filled(before,t)}
    prior_red = set()
    verification = check(before)
    while not verification["accepted"] and time.monotonic() < deadline:
        guard()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        fresh = native.capture_fresh(latest, timeout=min(0.55, remaining))
        if fresh is not None:
            latest = fresh
            if selection is not None:
                selection.observe(latest)
            verification = check(latest)
            if not verification["accepted"] and len(possible_red) >= 3:
                now = {c for c,t in possible_red.items() if red_filled(latest,t)}
                stable = now & prior_red
                prior_red = now
                if any(sum(c in stable for c in slot.cells) >= 3 for slot in slots):
                    boxes = red_boxes(latest)
                    if len(boxes) >= 3 and red_layout(latest, boxes, timed=False) is not None:
                        verification["mode"] = "red-handoff"
                        return latest, verification
        if not verification["accepted"]:
            time.sleep(min(poll_interval, max(0.0, deadline - time.monotonic())))
    if not verification["accepted"]:
        guard()
        latest = native.capture()
        verification = check(latest)
    return latest, verification


def consensus_assignments(solutions):
    if not solutions:
        return {}
    first = solutions[0]
    return {
        slot_id: word for slot_id, word in first.items()
        if all(solution.get(slot_id) == word for solution in solutions)
    }


def consensus_words(solutions):
    """Words present in every complete solution, independent of slot assignment."""
    if not solutions:
        return set()
    common = set(solutions[0].values())
    for solution in solutions[1:]:
        common.intersection_update(solution.values())
    return common


def word_slot_options(solutions):
    """Map each word to every slot it can occupy across the solution set."""
    options = {}
    for solution in solutions:
        for slot_id, word in solution.items():
            options.setdefault(word, set()).add(slot_id)
    return options


def verify_any_slot_changed(before_bgr, after_bgr, layout, slots) -> dict:
    """Verify a word by tile-color change or by the game removing solved cells."""
    checks = {
        slot.slot_id: verify_slot_changed(before_bgr, after_bgr, layout, slot)
        for slot in slots
    }
    matched = [slot_id for slot_id, result in checks.items() if result["accepted"]]
    if matched:
        return {
            "accepted": True,
            "mode": "tile-change",
            "matched_slot_ids": matched,
            "checks": checks,
        }

    # Some Wordscapes builds remove solved entries from the visible board
    # instead of leaving the cells green. Compare detected tile centers.
    try:
        after_layout = detect_grid(after_bgr)
    except (ValueError, cv2.error):
        after_layout = None

    if after_layout is not None and after_layout.occupied_count < layout.occupied_count:
        after_centers = [tile.center for tile in after_layout.tiles.values()]
        for slot in slots:
            expected = [
                cell for cell in slot.cells
                if not layout.tiles[cell].filled
            ]
            if not expected:
                continue
            missing = []
            for cell in expected:
                old_tile = layout.tiles[cell]
                tolerance = max(8.0, min(old_tile.width, old_tile.height) * 0.42)
                still_present = any(
                    math.dist(old_tile.center, center) <= tolerance
                    for center in after_centers
                )
                if not still_present:
                    missing.append(f"{cell.row},{cell.col}")
            required = max(1, math.ceil(len(expected) * 0.60))
            if len(missing) >= required:
                checks[slot.slot_id].update({
                    "accepted": True,
                    "grid_cells_removed": missing,
                    "grid_cells_required": required,
                    "grid_tiles_before": layout.occupied_count,
                    "grid_tiles_after": after_layout.occupied_count,
                })

    matched = [
        slot_id for slot_id, result in checks.items()
        if result["accepted"] and "grid_cells_removed" in result
    ]
    if matched:
        return {
            "accepted": True,
            "mode": "grid-shrink",
            "matched_slot_ids": matched,
            "grid_tiles_before": layout.occupied_count,
            "grid_tiles_after": after_layout.occupied_count,
            "checks": checks,
        }
    return {
        "accepted": False,
        "mode": None,
        "matched_slot_ids": [],
        "checks": checks,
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


def _skip_prompt_level(frame, tesseract_cmd=None, band=(.777, .824)):
    """Require both the numbered completion heading and the skip prompt."""
    w, h = frame.size
    if w >= h:
        return None

    def white_text(left, top, right, bottom):
        crop = frame.crop((int(w*left), int(h*top), int(w*right), int(h*bottom)))
        return np.asarray(crop.convert("RGB")).min(axis=2) > 210

    prompt = white_text(.30, band[0], .70, band[1])
    if not .02 < prompt.mean() < .16:
        return None
    # Completion banners have appeared at both upper and central heights.
    headings = [white_text(.16, .18, .84, .27),
                white_text(.10, .34, .90, .47)]
    if band[0] < .77:
        # The compact results heading rises as the medal appears. Keep
        # the original crops for the opening animation and older layouts.
        headings.insert(0, white_text(.16, .15, .84, .27))
        headings.append(white_text(.10, .23, .90, .326))
    headings = [mask for mask in headings if .025 < mask.mean() < .40]
    if not headings:
        return None
    cmd = resolve_tesseract_cmd(tesseract_cmd, required=False)
    if not cmd:
        return None

    def read(mask):
        binary = np.where(mask, 0, 255).astype(np.uint8)
        text = read_navigation_pixels(cmd,binary,psm=6)
        return "".join(text.upper().split())

    if read(prompt) != "TAPTOSKIP":
        return None
    for heading in headings:
        match = re.fullmatch(r"LEVEL([1-9]\d{0,5})COMPLETE", read(heading))
        if match:
            return int(match.group(1))
    return None


def _verified_skip(frame, cmd):
    # The compact seasonal layout puts the prompt above its usual band.
    # Keep the contact inside the same band that produced the exact text.
    for band in ((.777, .824), (.745, .787)):
        level = _skip_prompt_level(frame, cmd, band)
        if level is not None:
            return level, (frame.width // 2, round(frame.height * sum(band) / 2))
    return None


@trace_navigation("numbered completion")
def completion_level(frame, tesseract_cmd=None):
    reward = collect_completion(frame,tesseract_cmd)
    if reward is not None:
        return reward[0]
    prompt = _verified_skip(frame, tesseract_cmd)
    return prompt[0] if prompt else None


def skip_completion(native, level, *, guard, tesseract_cmd=None, popup_retry=None, perpetual=False):
    """Tap once after rechecking. Only return a verified next-level screen."""
    guard()
    current = native.capture()
    capture_navigation(current, "checking completion")
    collected = False
    if detect_star_rush_timeout(current,tesseract_cmd) is not None:
        # Never tap an underlying reward or LEVEL control through this modal.
        cleared=clear_popups(native,current,guard=guard,tesseract_cmd=tesseract_cmd,retry_state=popup_retry)
        if cleared is current:
            return None
        current=cleared
    close = detect_circled_close(current)
    if close is not None and not (popup_retry and popup_retry.ignore(current,close)):
        cleared = clear_popups(native, current, guard=guard, tesseract_cmd=tesseract_cmd,retry_state=popup_retry)
        if cleared is current:
            return None  # blocked or unconfirmed popup; do not tap behind it
        current = cleared
    reward = collect_completion(current,tesseract_cmd)
    if reward is not None:
        if reward[0] != level:
            return None  # a changed results screen must be recognized anew
        guard()
        native.tap(current,reward[1])
        collected = True
        print(f"Level {level} complete. Collected level reward.",flush=True)
    elif (prompt := _verified_skip(current, tesseract_cmd)) and prompt[0] == level:
        # Never use the skip coordinate merely because a reward heading
        # was detected. The exact TAP TO SKIP prompt must be present.
        guard()
        native.tap(current, prompt[1])
        print(f"Level {level} complete. Skipped the results animation.", flush=True)
    deadline = time.monotonic() + 8
    check_popup = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        guard()
        current = native.capture()
        capture_navigation(current, "waiting for next level")
        if detect_star_rush_timeout(current,tesseract_cmd) is not None:
            clear_popups(native,current,guard=guard,tesseract_cmd=tesseract_cmd,retry_state=popup_retry)
            time.sleep(.12)
            continue
        close = detect_circled_close(current)
        if close is not None and not (popup_retry and popup_retry.ignore(current,close)):
            # A popup can cover an otherwise recognizable next-level button.
            # Dismiss and obtain a new frame before touching anything behind it.
            clear_popups(native, current, guard=guard, tesseract_cmd=tesseract_cmd,retry_state=popup_retry)
            time.sleep(.12)
            continue
        if prize_dash_panel(current) is not None and detect_prize_dash(current,tesseract_cmd) is not None:
            current=clear_popups(native,current,guard=guard,tesseract_cmd=tesseract_cmd,retry_state=popup_retry)
            continue
        # Normal navigation takes priority over expensive full-screen popup OCR.
        button = detect_level_button(pil_to_bgr(current), tesseract_cmd=tesseract_cmd)
        if button is not None:
            if button.level == level + 1:
                return current
            break
        if not collected:
            reward = collect_completion(current,tesseract_cmd)
            if reward is not None and reward[0] == level:
                guard()
                native.tap(current,reward[1])
                collected = True
                print(f"Level {level} complete. Collected level reward.",flush=True)
                continue
        if time.monotonic() >= check_popup:
            if special_screen_hints(current)[1] and word_drop_entry(current,tesseract_cmd) is not None:
                return None
            current = clear_popups(native, current, guard=guard, tesseract_cmd=tesseract_cmd,retry_state=popup_retry)
            check_popup = time.monotonic() + 2.0
        time.sleep(.08)
    action = "Checking automatically." if perpetual else "Press F12 when ready."
    print(f"Level {level} complete. Waiting for LEVEL {level + 1}. {action}", flush=True)
    return None


def _entrance_stable(first,second):
    if first.size != second.size:
        return False
    w,h = first.size
    for top,bottom in ((.14,.57),(.62,.89)):
        rect = (round(.15*w),round(top*h),round(.85*w),round(bottom*h))
        a,b = (np.asarray(f.crop(rect).convert("L").resize((96,80)),dtype=np.int16)
               for f in (first,second))
        if np.mean(np.abs(a-b)>22) > .025:
            return False
    return True


class LevelOpenRetry:
    """Bounded input recovery for a verified but unresponsive LEVEL control."""
    def __init__(self, session=None):
        self.session = session
        self.reset()

    def recovering(self, level):
        return self.session is not None and self.session.stalled_entrance == level

    def reset(self):
        self.level = None
        self.failures = 0
        self.attempts = []

    def profile(self, button, native):
        if self.level != button.level:
            self.reset()
            self.level = button.level
        x,y = button.center
        width = button.bounds[2]
        held = getattr(native,"supports_held_tap",False) is True
        if self.recovering(button.level):
            if self.session.entrance_retry_sent:
                if self.session.supervisor:
                    raise EntranceBlocked
                print(f"LEVEL {button.level} still blocked after reconnect. F12 retries.", flush=True)
                raise PauseRequested()
            return (x-round(.18*width),y),({"hold":.18} if held else {})
        if self.failures == 0:
            return (x,y),{}
        if self.failures == 1:
            # An input event can be delivered without being registered by
            # the app. Vary contact duration before changing the tap point.
            return ((x,y),{"hold":.15}) if held else ((x-round(.18*width),y),{})
        return (x+round(.18*width),y),({"hold":.20} if held else {})

    def failed(self, frame, point, options):
        self.failures += 1
        self.attempts.append({"point":list(point),"hold":options.get("hold",.06)})
        if self.recovering(self.level):
            if self.session.supervisor:
                raise EntranceBlocked
            print(f"LEVEL {self.level} did not open after reconnect. Paused for F12.", flush=True)
            raise PauseRequested()
        if self.failures >= 3:
            # The game may be frozen or have an undisclosed modal/input issue.
            # Never pretend a successful HID call proves the game opened.
            try:
                DIAGNOSTICS.mkdir(parents=True,exist_ok=True)
                frame.save(DIAGNOSTICS/"home_input_stall.png")
                (DIAGNOSTICS/"home_input_stall.json").write_text(json.dumps(
                    {"level":self.level,"attempts":self.attempts,
                     "reason":"verified LEVEL button did not transition"},indent=2),encoding="utf-8")
            except OSError as exc:
                print(f"Could not save home input diagnostics: {exc}",flush=True)
            if self.session is not None and frame.info.get("native_frame_id") is not None:
                self.session.stalled_entrance = self.level
                self.session.entrance_retry_sent = False
                raise NativeConnectionLost(
                    f"LEVEL {self.level} did not open after three contacts. "
                    "Refreshing iPhone input and video before one verified retry")
            print(f"LEVEL {self.level} is still visible after three verified input attempts. "
                  "Paused to avoid repeating taps. Check the game, then F12 to retry.",
                  flush=True)
            raise PauseRequested()


def open_level_if_visible(native, frame, *, guard, tesseract_cmd=None, button=None,
                          already_scanned=False, retry_state=None, resync_home=False, slot_count=None):
    """Reconfirm the label, use one bounded contact profile, verify transition."""
    if button is None and not already_scanned:
        button = detect_level_button(pil_to_bgr(frame), tesseract_cmd=tesseract_cmd)
    if button is None:
        return frame, None

    recovering = retry_state is not None and retry_state.recovering(button.level)
    control = getattr(getattr(retry_state,"session",None),"supervisor",None)
    if control and not control.permits(button.level):
        raise ValueError("Unexpected level after confirmed completion.")
    # The home screen can fade in while OCR is running. Retry a missing
    # label briefly, but never tap a different level or an unverified button.
    if resync_home and not home_landmarks(pil_to_bgr(frame)):
        return frame, None
    for attempt in range(6):
        guard()
        if recovering or control or resync_home:
            prior_id = frame.info.get("native_frame_id")
            frame = native.capture_fresh(frame, timeout=1.5)
            if (frame is None or prior_id is None or
                    frame.info.get("native_frame_id", -1) <= prior_id):
                raise ValueError("Waiting for a new native frame after reconnect.")
        else:
            frame = native.capture()
        capture_navigation(frame, "confirming LEVEL button")
        image = pil_to_bgr(frame)
        current = detect_level_button(image, tesseract_cmd=tesseract_cmd)
        if resync_home:
            # Overriding a stale level needs the original plus two fresh,
            # consecutive, unobstructed home frames. Never vote through a miss.
            if (current is None or current.level!=button.level
                    or any(abs(a-b)>8 for a,b in zip(button.bounds,current.bounds))
                    or not home_landmarks(image)
                    or detect_circled_close(frame) is not None
                    or detect_star_rush_timeout(frame,tesseract_cmd) is not None
                    or (prize_dash_panel(frame) is not None and detect_prize_dash(frame,tesseract_cmd) is not None)):
                return frame, None
            if attempt==0:
                continue
            break
        if current is not None:
            if current.level != button.level:
                raise ValueError("Level button changed before tap; press F12 to rescan.")
            break
        if attempt < 5:
            time.sleep(.25)
    else:
        raise ValueError("Level button changed before tap; press F12 to rescan.")
    if (recovering or control) and any(abs(a-b) > 8 for a,b in zip(button.bounds,current.bounds)):
        raise ValueError("Level button moved after reconnect; rescanning.")
    point, options = ((current.center,{}) if retry_state is None
                      else retry_state.profile(current,native))
    print(f"Level button detected: LEVEL {current.level} at {point}. Opening puzzle.", flush=True)
    if options or point!=current.center:
        print(f"Level entrance recovery: verified interior tap with "
              f"{round(options.get('hold',.06)*1000)}ms contact.",flush=True)
    guard()
    if recovering:
        # Reserve the one remaining attempt even if the USB acknowledgement fails.
        retry_state.session.entrance_retry_sent = True
    native.tap(frame, point, **options)
    deadline = time.monotonic() + (4.0 if retry_state is not None and retry_state.failures else 7.0)
    latest = frame
    x, y, w, h = current.bounds
    original = pil_to_bgr(frame)[y:y+h, x:x+w]
    while time.monotonic() < deadline:
        guard()
        fresh = native.capture_fresh(latest, timeout=0.5)
        if fresh is None:
            continue
        latest = fresh
        capture_navigation(latest, "waiting for puzzle to open")
        image = pil_to_bgr(latest)
        patch = image[y:y+h, x:x+w]
        if patch.shape != original.shape:
            raise ValueError("Screen size changed while opening level.")
        if np.mean(cv2.absdiff(original, patch)) < 8:
            continue
        # A complete physical ring after a verified tap ends the wait.
        # It cannot authorize a swipe. The caller still reads every letter.
        if ((slot_count and _slot_boxes(image,slot_count)) or
                detect_level_button(image, tesseract_cmd=tesseract_cmd) is None):
            # Avoid building anchors mid-animation. Compare only the grid
            # and wheel, ignoring timer changes and moving header artwork.
            time.sleep(.22)
            guard()
            last = native.capture()
            until = time.monotonic()+.50
            while time.monotonic() < until:
                guard()
                newer = native.capture_fresh(last,timeout=.09)
                if newer is None:
                    break
                stable = _entrance_stable(last,newer)
                last = newer
                if stable:
                    break
                time.sleep(.045)
            if retry_state is not None:
                retry_state.reset()
            return last, current.level
    if retry_state is not None:
        retry_state.failed(latest,point,options)
    raise ValueError(f"LEVEL {current.level} did not open after one verified contact.")


def _same_play_surface(reference, current, wheel, layout):
    """Check the wheel glyphs and existing green tiles before reusing coordinates."""
    if reference.shape != current.shape or not wheel:
        return False
    radius = max(8, round(current.shape[1] * .052))
    for glyph in wheel:
        x, y = map(round, glyph.center)
        if x < radius or y < radius or x+radius > current.shape[1] or y+radius > current.shape[0]:
            return False
        region = np.s_[y-radius:y+radius:2, x-radius:x+radius:2]
        original = reference[region].mean(axis=2)
        latest = current[region].mean(axis=2)
        # Compare glyph contrast independently of background brightness.
        if original.std() < 20 or latest.std() < 20:
            return False
        correlation = np.mean((original-original.mean()) * (latest-latest.mean()))
        if correlation < .65 * original.std() * latest.std():
            return False
    return layout is None or all(_green_face(current, t) >= .35 for t in layout.tiles.values() if t.filled)


def _record_fill(layout, solutions, word, matched):
    """Commit only a uniquely verified slot and retain consistent fills."""
    if len(matched) != 1:
        return []
    slot_id = matched[0]
    viable = [s for s in solutions if s.get(slot_id) == word]
    slot = next((s for s in layout.slots if s.slot_id == slot_id), None)
    if not viable or slot is None or len(word) != slot.length:
        return []
    for cell, letter in zip(slot.cells, word):
        layout.tiles[cell] = replace(layout.tiles[cell], filled=True, letter=letter)
    return viable


def open_word_drop(native, frame, target, *, guard, tesseract_cmd=None):
    """Recheck on up to six frames, never tap on color evidence alone."""
    for _ in range(6):
        guard()
        fresh = native.capture_fresh(frame,timeout=.35)
        if fresh is None:
            fresh = native.capture()
        frame = fresh
        capture_navigation(frame, "confirming Word Drop entrance")
        confirmed = word_drop_entry(frame,tesseract_cmd)
        if confirmed is not None:
            if (abs(confirmed[0]-target[0]) <= .05*frame.width
                    and abs(confirmed[1]-target[1]) <= .045*frame.height):
                guard()
                native.tap(frame,confirmed)
                return True
            # Layout shifted; require a new confirmation at its new location.
            target = confirmed
        time.sleep(.08)
    return False


def catalog_next_level(entry, accounted):
    """A complete known answer set is enough to enter navigation mode."""
    if not entry or not isinstance(entry.get("level"), int):
        return None
    answers = {str(w).upper() for w in entry.get("answers", [])}
    return entry["level"] + 1 if answers and answers <= set(accounted) else None


def recovery_delay(streak):
    """Fast recovery from animation, bounded polling on unknown screens."""
    return min(3.0, .35 * 2 ** min(max(streak - 1, 0), 4))


def wait_for_recovery(seconds, guard):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        guard()
        time.sleep(min(.1, max(0, deadline - time.monotonic())))
    guard()


def eligible_words(words, blocked, attempts, max_attempts=3):
    return sorted(
        (word for word in words - blocked if attempts.get(word, 0) < max_attempts),
        key=lambda word: (-len(word), word),
    )


def run_interactive(native: NativeIOS, args, stop, *, controls=None) -> None:
    with monitor_navigation(DIAGNOSTICS):
        if hasattr(args,"_launch_recording"):
            recording = args._launch_recording
            device = recording.attach(native) if recording is not None else native
            _run_interactive(device,args,stop,controls=controls)
        elif getattr(args, "record_session", False):
            from phonebotcore.lab.session import record_session
            with record_session(native, Path("lab-runs")/"ios-sessions",
                                max_frames=getattr(args, "record_frames", 120)) as recorded:
                _run_interactive(recorded, args, stop, controls=controls)
        else:
            _run_interactive(native, args, stop, controls=controls)


def _run_interactive(native: NativeIOS, args, stop, *, controls=None) -> None:
    if controls is None:
        controls = getattr(args,"_answer_controls",None)
    hotkeys = Hotkeys() if controls is None else controls
    dictionary_path = Path(args.dictionary)
    if not dictionary_path.exists():
        raise FileNotFoundError(
            f"Dictionary not found: {dictionary_path}. Run scripts/get_dictionary.py first."
        )
    lexicon = Lexicon.from_file(dictionary_path)
    print(f"Loaded {len(lexicon.words):,} dictionary words from {dictionary_path}.", flush=True)

    bank_path = Path(args.answer_bank).resolve() if args.answer_bank else None
    entries = load_answer_bank(bank_path)
    extra_path = bank_path.with_name(bank_path.stem + ".learned.jsonl") if bank_path else None
    extra = supplements(extra_path, lexicon) if extra_path else {}
    if extra:
        updated = []
        for row in entries:
            more = extra.get((row.get("level"), row.get("wheel")), set()) - set(row["answers"])
            if more and row.get("catalog"):
                answers = row["answers"] + sorted(more)
                row = dict(row, answers=answers, slot_lengths=sorted(map(len, answers)), tile_count=None)
            updated.append(row)
        entries = IndexedAnswerBank(updated)
    levels = sorted({str(entry.get("level")) for entry in entries})
    print(f"Answer bank: {bank_path} | {len(entries)} puzzles"
          + (" | levels " + ", ".join(levels) if 0 < len(levels) <= 12 else ""),
          flush=True)
    if not bank_path or not bank_path.is_file():
        print("Answer bank missing. Using dictionary only.", flush=True)

    if getattr(args,"answer_list",False):
        from .answer_list import play
        return play(native,args,stop,hotkeys,entries,lexicon=lexicon)

    active_signature = None
    active_answer_bank = None
    active_completed_words: set[str] = set()
    verified_words: set[str] = set()
    perpetual = args.max_words == 0
    rescan_next = perpetual and getattr(args, "_perpetual_active", False)
    retry_lost_match = True
    expected_next = None
    transition_confirmed = False
    transition_since = None
    last_transition_popup = 0.0
    quick_until = 0.0
    home_wait_until = 0.0
    last_activity_at = time.monotonic()
    # Keep evidence, never coordinates, across an automatic USB reconnect.
    session = getattr(args, "_word_session", None) if rescan_next else None
    if session is None:
        session = Session()
    args._word_session = session
    control = session.supervisor = getattr(args,"_control",None)
    if control and rescan_next:
        last_activity_at = control.activity
        expected_next = control.expected
        transition_confirmed = expected_next is not None
    drop_session = getattr(args,"_live_drop",None) if control and rescan_next else None
    if drop_session is None:
        drop_session = DropSession(active=getattr(args, "_drop_session_active", False))
    if control:
        args._live_drop = drop_session
    numbered = NumberedQueue.recover(control) if rescan_next else NumberedQueue()
    bank_first_state = BankFirstState()
    wheel_recovery_state = WheelRecoveryState()
    geometry_history = VerifiedBoardWords()
    popup_retry = PopupRetryState()
    home_input_retry = LevelOpenRetry(session if perpetual else None)
    red_state = RedPlayState()
    if perpetual:
        bank_first_state.session = wheel_recovery_state.session = red_state.session = session
        red_state.supplemental_path = extra_path
    red_missing_scans = 0
    opened_level_hint = control.opened if control and rescan_next else None
    wheel_cache = WheelReadCache()
    bank_first_enabled = perpetual and not getattr(args, "geometry_first", False)
    drop_reference = None
    cached_drop_wheel = []
    # Do not re-enter the same daily special after it has been completed.
    drop_entry_blocked = getattr(args, "_drop_entry_blocked", False)
    first_scan = True
    drop_frequencies = catalog_frequencies(entries)
    recovery_streak = 0
    attempted_words = {}

    def advance_results(finished):
        nonlocal numbered, opened_level_hint, active_signature, active_answer_bank
        nonlocal expected_next, transition_confirmed, transition_since, made_progress, quick_until
        if control:
            if (control.opened or (control.record and control.level)) and finished != (control.opened or control.level):
                raise ConflictingBoard
            if control.expected and finished != control.expected-1:
                raise ConflictingBoard
            control.clear(finished)
        session.records.clear()
        numbered = NumberedQueue()
        wheel_recovery_state.reset()
        geometry_history.reset()
        opened_level_hint = None
        active_signature = active_answer_bank = None
        active_completed_words.clear()
        verified_words.clear()
        expected_next = finished + 1
        transition_confirmed = True
        transition_since = time.monotonic()
        made_progress = True
        frame = skip_completion(
            native, finished, guard=lambda: hotkeys.guard(stop), perpetual=perpetual,
            tesseract_cmd=args.tesseract_cmd,popup_retry=popup_retry,
        )
        quick_until = time.monotonic() + 1.25
        if frame is not None and args.max_words != 0:
            print(f"Press F12 to open LEVEL {finished + 1}.", flush=True)
        return frame

    def retain_solver_history(state):
        geometry_history.merge(state.reference,state.wheel,state.anchors,
                               state.confirmed,state.attempts,_same_play_surface)

    while not stop.is_set():
        automatic_rescan = rescan_next
        rescan_next = False
        auto_initial = False
        if not automatic_rescan:
            startup = getattr(args, "startup", None)
            auto_initial = bool(startup is not None and startup.consume_start())
            if auto_initial:
                if stop.is_set() or hotkeys.stopped():
                    args._perpetual_active = False
                    return
                print("AutoLaunch: starting play automatically.", flush=True)
            elif not hotkeys.wait_to_start(stop):
                args._perpetual_active = False
                return
        running = perpetual
        args._perpetual_active = perpetual
        made_progress = False
        exhausted = False
        drop_candidate_sent = False
        queue_active = False
        red_candidate_sent = False
        frame = None
        try:
            resume_catalog=None
            if not automatic_rescan:
                last_activity_at = time.monotonic()
                session.progress()
                if control:
                    control.surface = None
                    control.record = control.expected = control.opened = control.level = None
                    control.wheel = ""
                    control.stage = 0
                    control.progress()
                    control.enter(Phase.SCAN)
                session.records.clear()
                numbered = NumberedQueue()
                resume_catalog=catalog_resume_snapshot(red_state)
                expected_next = None
                transition_confirmed = False
                transition_since = None
                last_transition_popup = 0.0
                home_wait_until = 0.0
                recovery_streak = 0
                attempted_words.clear()
                bank_first_state.reset()
                wheel_recovery_state.reset()
                geometry_history.reset()
                popup_retry.reset()
                home_input_retry.reset()
                session.stalled_entrance = None
                session.entrance_retry_sent = False
                red_state.reset()
                red_missing_scans = 0
                opened_level_hint = None
                # An explicit manual resume may recover a stale bonus latch.
                if not drop_session.active:
                    drop_entry_blocked = False
                    args._drop_entry_blocked = False
                if perpetual:
                    print("Perpetual play active. F12 pauses; Esc exits.", flush=True)
            hotkeys.guard(stop)
            print(
                ("Checking next-level screen..." if expected_next is not None or time.monotonic() < home_wait_until
                 else "Checking for navigation or an active puzzle...") if automatic_rescan
                else ("AutoLaunch: capturing and analyzing the current board..." if auto_initial
                      else "F12 received; capturing and analyzing the current board..."),
                flush=True,
            )
            capture_started = time.perf_counter()
            capture_seconds = 0.0
            report = layout = wheel = None
            previous_failed_scan = None
            level_complete = False
            if expected_next is not None and transition_since is None:
                transition_since = time.monotonic()
                print(f"Transition: waiting for Level {expected_next}, skipping crossword OCR.",flush=True)
            for attempt in range(3):
                frame_started = time.perf_counter()
                frame = native.capture()
                if control:
                    control.tick(frame)
                    if control.phase == Phase.WATCH:
                        seen = consensus(native,frame,args.tesseract_cmd,lambda:hotkeys.guard(stop))
                        blocked = f"Level {session.stalled_entrance} home button"
                        if seen != blocked and control.wake(seen):
                            last_activity_at = control.activity
                            session.progress()
                            numbered = NumberedQueue.recover(control,numbered)
                        else:
                            wait_for_recovery(5,lambda:hotkeys.guard(stop))
                        queue_active = level_complete = True
                        break
                if (session.stage >= (60 if control else 120) and not session.reconnected and session.stale >= 0
                        and frame.info.get("native_frame_id") is not None):
                    hotkeys.guard(stop)
                    probe = native.capture_fresh(frame, timeout=1.5)
                    if probe is None:
                        session.stale += 1
                        if session.stale >= 2:
                            session.reconnected = True
                            raise NativeConnectionLost("Watchdog: video stopped publishing new frames")
                        level_complete = True
                        break
                    session.stale = -1  # healthy, probe once per stall
                    frame = probe
                capture_navigation(frame)
                observation = FrameObservation(frame,pil_to_bgr)
                if (control and not drop_session.active and expected_next is None
                        and opened_level_hint is None and (numbered.record is None or numbered.restoring)
                        and control.same_board(observation.image,_same_play_surface)):
                    # This is a level hint only. The queue still has to read
                    # the live ring, match the bank and pass fresh preflight.
                    opened_level_hint = control.level
                    print(f"Verified retained board for LEVEL {control.level}.",flush=True)
                if resume_catalog is not None:
                    resumed=catalog_resume_hint(resume_catalog,frame,observation.image,_same_play_surface)
                    resume_catalog=None
                    if resumed is not None:
                        opened_level_hint=resumed
                        print(f"Answer bank: retained LEVEL {resumed} after F12 on the verified same board.",flush=True)
                capture_seconds += time.perf_counter() - frame_started
                # Star Rush expiry may obscure a valid board or home screen.
                # Explicitly choose the verified free decline, before cached
                # crossword recovery, generic close icons, or home buttons.
                if detect_star_rush_timeout(frame,args.tesseract_cmd) is not None:
                    cleared=clear_popups(native,frame,guard=lambda:hotkeys.guard(stop),
                                         tesseract_cmd=args.tesseract_cmd,retry_state=popup_retry)
                    made_progress=made_progress or cleared is not frame
                    level_complete=True
                    break
                # Prize Dash can obscure a valid but non-interactive LEVEL
                # button. Handle the positively identified modal first.
                prize_panel=prize_dash_panel(frame) if perpetual else None
                prize=(detect_prize_dash(frame,args.tesseract_cmd,panel=prize_panel)
                       if prize_panel is not None else None)
                if prize is not None:
                    cleared=clear_popups(native,frame,guard=lambda:hotkeys.guard(stop),
                                         tesseract_cmd=args.tesseract_cmd,retry_state=popup_retry)
                    made_progress=made_progress or cleared is not frame
                    level_complete=True
                    break
                # A positively identified, unfinished event board with
                # a matching physical wheel is stronger evidence than
                # generic popup/LEVEL searches. Those scans can take tens
                # of seconds under CPU load. Explicit reward/expiry modals
                # above always win; re-enable generic navigation after a
                # failed event scan or if identity is lost.
                early_event=None
                if perpetual and expected_next is None and not drop_session.active:
                    if red_state.layout is not None and red_state.idle_scans==0:
                        tracked=red_state.stabilize(frame,None,observation.image,_same_play_surface)
                        if tracked is not None and any(not t.filled for t in tracked.tiles.values()):
                            early_event=tracked
                    if (early_event is None and red_state.identity is None
                            and bank_first_state.entry is not None and bank_first_state.reference is not None
                            and _same_play_surface(bank_first_state.reference,observation.image,
                                                   bank_first_state.wheel,None)):
                        handoff_boxes=observation.read("red.boxes",lambda: red_boxes(frame))
                        if len(handoff_boxes)>=3:
                            handoff=observation.read("red",lambda:red_layout(
                                frame,boxes=handoff_boxes,timed=False,tesseract_cmd=args.tesseract_cmd))
                            if handoff is not None and len(handoff.slots)>=2 and any(
                                    not t.filled for t in handoff.tiles.values()):
                                early_event=handoff
                if early_event is not None:
                    home_wait_until=0.0
                # Generic close recognition belongs to unverified or stalled
                # screens, not every successfully retained crossword.
                close = detect_circled_close(frame) if perpetual and early_event is None else None
                if close is not None and not popup_retry.ignore(frame,close):
                    cleared = clear_popups(
                        native, frame, guard=lambda:hotkeys.guard(stop),
                        tesseract_cmd=args.tesseract_cmd,retry_state=popup_retry,
                    )
                    if cleared is not frame:
                        made_progress = True
                        level_complete = True
                        break
                def branded_home():
                    return observation.read("home.landmarks",lambda:home_landmarks(observation.image))

                def read_home_probe():
                    return observation.read("home.probe", lambda: detect_level_button(
                        observation.image,tesseract_cmd=args.tesseract_cmd,return_probe=True))

                def queue_screen():
                    if branded_home():
                        return False
                    if numbered.matches(frame, observation.image, _same_play_surface):
                        return True
                    if level_screen_geometry_hint(observation.image):
                        probe = read_home_probe()
                        button = probe.button if isinstance(probe, LevelScreenProbe) else probe
                        if button is not None:
                            return False
                    counter, entrance = observation.read("special.hints", lambda: special_screen_hints(frame))
                    if entrance and word_drop_entry(frame, args.tesseract_cmd) is not None:
                        return False
                    return not counter or word_drop_count(frame, args.tesseract_cmd) is None

                # Results can arrive before the last catalog answer, especially
                # after a restart. Only advance on an explicit matching result.
                if (numbered.record is not None and expected_next is None
                        and attempt == 0 and not drop_session.active and close is None
                        and not numbered.matches(frame, observation.image, _same_play_surface)):
                    finished_queue = observation.read("completion", lambda: completion_level(
                        frame, args.tesseract_cmd))
                    if finished_queue == numbered.level:
                        frame = advance_results(finished_queue)
                        level_complete = True
                        break

                # A numbered puzzle with a unique answer set needs no grid.
                # Route every frame through popup and transition guards first.
                if (bank_first_enabled and entries and attempt == 0 and close is None
                        and expected_next is None and early_event is None
                        and not drop_session.active and not numbered.deferred
                        and ((red_state.identity is None and bank_first_state.entry is None)
                             or (numbered.restoring and control is not None
                                 and control.same_board(observation.image,_same_play_surface)))
                        and queue_screen()):
                    sent = numbered.step(native, observation, entries, session,
                        opened_level_hint, args.tesseract_cmd, wheel_cache,
                        guard=lambda: hotkeys.guard(stop), to_bgr=pil_to_bgr,
                        same_surface=_same_play_surface, build_path=build_wheel_path)
                    if (control and numbered.record is control.record and control.record
                            and numbered.matches(frame,observation.image,_same_play_surface)):
                        control.remember(observation.image,numbered.wheel)
                    if numbered.deferred:
                        bank_first_state.fallback_reason = "numbered answer pass finished"
                        if sent is False:
                            # The final fill can still be animating. A full grid
                            # scan here can run long after the home screen appears.
                            wait_for_recovery(.65, lambda: hotkeys.guard(stop))
                            queue_active = level_complete = True
                            break
                    if sent is True:
                        # A first submission is bounded queue activity, not a
                        # confirmed fill. Failed preflights never renew time.
                        last_activity_at = time.monotonic()
                        if control:
                            control.progress(verified=False)
                        session.progress()
                        recovery_streak = 0
                    if sent is not False:
                        queue_active = True
                        level_complete = True
                        break
                # If both the physical wheel and known board still match,
                # this is regular play, not a special puzzle or navigation.
                # Do not launch unrelated OCR subprocesses on that frame.
                regular_allowed = perpetual and expected_next is None and not drop_session.active
                retained_recovery = bool(
                    bank_first_enabled and regular_allowed
                    and wheel_recovery_state.reference is not None
                    and wheel_recovery_state.matches(observation.image,_same_play_surface))
                verified_regular = bool(regular_allowed and (
                    retained_recovery
                    or (bank_first_state.entry is not None and bank_first_state.reference is not None
                        and same_identity(bank_first_state,bank_first_state.reference,
                                          observation.image,_same_play_surface))
                    or geometry_history.matches(observation.image,_same_play_surface)))
                # The logo/outline of a bonus entrance is also home evidence.
                # Recognize its two labels BEFORE the generic LEVEL wait or a
                # retained crossword/recovery queue can swallow the frame.
                # Even a stale regular identity must yield to a verified entrance.
                special_hints = (observation.read("special.hints",lambda: special_screen_hints(frame))
                                 if perpetual and attempt == 0 and early_event is None else (False,False))
                scan_home = perpetual and early_event is None and (
                    (automatic_rescan and (not verified_regular or expected_next is not None
                         or time.monotonic() < home_wait_until))
                    or ((automatic_rescan or attempt == 0)
                        and level_screen_geometry_hint(observation.image)))
                def read_catalog_board(seeds):
                    def wheel_on_frame():
                        return observation.read("wheel.strict",lambda: detect_wheel_letters(
                            observation.image,tesseract_cmd=args.tesseract_cmd,
                            cache=wheel_cache,require_ring=True))
                    if entries and not seeds and not white_board_hint(frame):
                        colored = observation.read("red.catalog_color",lambda: recover_colored_catalog(
                            frame,entries,wheel_on_frame,observation.image.shape,
                            opened_level_hint,args.tesseract_cmd))
                        if colored is not None:
                            return colored
                    blank = observation.read("red.catalog_light",lambda: catalog_light_bootstrap(
                        frame,entries,wheel_on_frame,observation.image.shape,
                        boxes=seeds,level_hint=opened_level_hint))
                    if blank is not None or not entries:
                        return blank
                    return observation.read("red.catalog_color",lambda: recover_colored_catalog(
                        frame,entries,wheel_on_frame,observation.image.shape,
                        opened_level_hint,args.tesseract_cmd))

                if scan_home and not special_hints[1]:
                    prior_home = read_home_probe()
                    prior_button = (prior_home.button if isinstance(prior_home,LevelScreenProbe)
                                    else prior_home)
                else:
                    prior_button = None
                if perpetual and attempt == 0 and early_event is None:
                    entry = (word_drop_entry(frame,args.tesseract_cmd)
                             if prior_button is None and (special_hints[1]
                                 or time.monotonic() < home_wait_until
                                 or (not verified_regular and (expected_next is not None
                                     or first_scan or recovery_streak or drop_session.active)))
                             else None)
                    if entry is not None:
                        # Seeing the same entrance just after a tap does NOT
                        # prove the bonus finished. The tap may have been lost
                        # to animation; only a zero counter can prove completion.
                        if drop_session.active and drop_session.count == 0:
                            drop_session.reset()
                            args._drop_session_active = False
                            drop_reference,cached_drop_wheel = None,[]
                            drop_entry_blocked = args._drop_entry_blocked = True
                        if drop_entry_blocked:
                            print("Word Drop already completed; waiting for numbered levels.",flush=True)
                        else:
                            print(f"Word Drop entrance detected at {entry}; confirming.",flush=True)
                            if open_word_drop(native,frame,entry,
                                              guard=lambda:hotkeys.guard(stop),
                                              tesseract_cmd=args.tesseract_cmd):
                                drop_session.reset()
                                if control:
                                    control.enter(Phase.SPECIAL)
                                drop_session.active = True
                                args._drop_session_active = True
                                drop_reference,cached_drop_wheel = None,[]
                                bank_first_state.reset()
                                wheel_recovery_state.reset()
                                geometry_history.reset()
                                red_state.reset()
                                red_missing_scans = 0
                                opened_level_hint = None
                                numbered = NumberedQueue()
                                active_signature = active_answer_bank = None
                                active_completed_words.clear()
                                verified_words.clear()
                                attempted_words.clear()
                                expected_next = transition_since = None
                                transition_confirmed = False
                                home_wait_until = 0.0
                                made_progress = True
                                print("Opening Special Puzzle: Word Drop.",flush=True)
                                wait_for_recovery(.35,lambda:hotkeys.guard(stop))
                            else:
                                print("Word Drop entrance confirmation obscured; retrying.",flush=True)
                        level_complete = True
                        break
                # A completed event may still have board-like animation or
                # capsule outlines. Check its exact numbered result before
                # grid reconstruction, generic popup OCR or a wheel reread.
                # Modal, bonus and visible home controls keep priority.
                if (perpetual and attempt == 0 and early_event is None
                        and prior_button is None and not drop_session.active
                        and not any(special_hints) and not verified_regular
                        and red_state.level is not None and red_state.layout is not None
                        and (red_state.idle_scans or all(
                            t.filled for t in red_state.layout.tiles.values()))):
                    result = observation.read("completion", lambda: completion_level(
                        frame, args.tesseract_cmd))
                    if result == red_state.level:
                        red_state.reset()
                        red_missing_scans = 0
                        frame = advance_results(result)
                        level_complete = True
                        break
                # A numbered LEVEL button is affirmative navigation evidence.
                # It must win even over a stale wheel, bank, or event identity.
                # A cheap shape gate preserves the fast path on a known board.
                if scan_home:
                    home_probe = read_home_probe()
                    if isinstance(home_probe,LevelScreenProbe):
                        early_button = home_probe.button
                        home_pending = home_probe.waiting_for_label
                    else:
                        early_button = home_probe
                        home_pending = early_button is not None
                    observation.read("home",lambda:early_button)
                    if early_button is not None:
                        home_wait_until = time.monotonic() + 1.5
                        if expected_next is not None and early_button.level != expected_next:
                            print(f"Visible LEVEL {early_button.level} supersedes stale expected LEVEL {expected_next}; rechecking before tap.",flush=True)
                        try:
                            frame,opened_level = open_level_if_visible(
                                native,frame,guard=lambda:hotkeys.guard(stop),
                                tesseract_cmd=args.tesseract_cmd,button=early_button,already_scanned=True,
                                retry_state=home_input_retry)
                        except ValueError as exc:
                            # A changing/obscured home button is navigation,
                            # never a reason to invoke crossword reconstruction.
                            print(f"Level screen changed during opening; waiting for a fresh button ({exc}).",flush=True)
                            home_wait_until = time.monotonic() + 1.5
                            level_complete = True
                            break
                        if opened_level is not None:
                            if transition_since is not None:
                                print(f"Transition to Level {opened_level}: {time.monotonic()-transition_since:.2f}s.",flush=True)
                            expected_next = transition_since = None
                            transition_confirmed = False
                            home_wait_until = 0.0
                            drop_session.reset()
                            args._drop_session_active = False
                            drop_reference,cached_drop_wheel = None,[]
                            drop_entry_blocked = args._drop_entry_blocked = False
                            active_signature = active_answer_bank = None
                            active_completed_words.clear()
                            verified_words.clear()
                            attempted_words.clear()
                            bank_first_state.reset()
                            wheel_recovery_state.reset()
                            geometry_history.reset()
                            popup_retry.reset()
                            red_state.reset()
                            red_missing_scans = 0
                            numbered = NumberedQueue()
                            opened_level_hint = opened_level
                            if control:
                                control.opening(opened_level)
                            made_progress = True
                            print(f"Level {opened_level} opened; checking answer bank.",flush=True)
                        level_complete = True
                        break
                    if home_pending and branded_home():
                        # A title and footer identify the app, never a tap.
                        # Skip grid / wheel reconstruction on this home frame.
                        if control and control.phase != Phase.NAV:
                            control.enter(Phase.NAV)
                            print("Wordscapes home recognized. Waiting for a complete level label.",flush=True)
                        if time.monotonic()-last_transition_popup >= 6:
                            cleared = clear_popups(native,frame,guard=lambda:hotkeys.guard(stop),
                                tesseract_cmd=args.tesseract_cmd,retry_state=popup_retry)
                            last_transition_popup=time.monotonic()
                            made_progress = cleared is not frame
                        level_complete = True
                        break
                    if home_pending or time.monotonic() < home_wait_until:
                        # An unreadable capsule is ambiguous, not proof of
                        # home. First try retained physical event identity
                        # (wheel and live faces), even if the current palette
                        # produces no fresh colored seeds. A verified LEVEL
                        # button above still takes precedence.
                        live_board=red_state.stabilize(frame,None,observation.image,_same_play_surface)
                        if live_board is None:
                            home_boxes=observation.read("red.boxes",lambda: red_boxes(frame))
                            home_timed=(observation.read("red.timer",lambda: red_timer(
                                frame,args.tesseract_cmd)) if len(home_boxes)<3 else False)
                            if len(home_boxes)>=3 or home_timed:
                                live_board=observation.read("red",lambda: red_layout(
                                    frame,boxes=home_boxes,timed=home_timed,
                                    tesseract_cmd=args.tesseract_cmd))
                            # The bottom arc of a white letter wheel can look like
                            # an empty LEVEL capsule. Check the same exact catalog
                            # evidence used by the normal route before waiting.
                            if (live_board is None and len(home_boxes)<3 and not drop_session.active
                                    and not any(special_hints)
                                    and (white_board_hint(frame) or session.stage>=5 or opened_level_hint is not None
                                         or (entries and not automatic_rescan))):
                                verified = read_catalog_board(home_boxes)
                                if verified is not None:
                                    live_board = verified[0]
                                    print(f"Verified LEVEL {verified[1]} grid and wheel despite ambiguous home outline.",flush=True)
                        if live_board is not None and len(live_board.slots)>=2:
                            home_pending=False
                            home_wait_until=0.0
                            verified_regular=retained_recovery=False
                    if home_pending or time.monotonic() < home_wait_until:
                        if home_pending:
                            if time.monotonic() >= home_wait_until:
                                print("Ambiguous home outline; waiting for a readable LEVEL button or verified board.",flush=True)
                                DIAGNOSTICS.mkdir(parents=True,exist_ok=True)
                                frame.save(DIAGNOSTICS/"navigation_wait.png")
                            home_wait_until = time.monotonic() + 1.5
                        if time.monotonic()-last_transition_popup >= 2:
                            cleared = clear_popups(native,frame,guard=lambda:hotkeys.guard(stop),
                                                   tesseract_cmd=args.tesseract_cmd,retry_state=popup_retry)
                            last_transition_popup = time.monotonic()
                            if cleared is not frame:
                                made_progress = True
                        level_complete = True
                        break
                # Give the expected button several fresh chances between
                # costly full-screen OCR scans. Never tap from this shortcut.
                if (perpetual and attempt == 0 and transition_confirmed
                        and expected_next is not None and not drop_session.active
                        and time.monotonic() < quick_until):
                    button = observation.read("home", lambda: detect_level_button(
                        observation.image, tesseract_cmd=args.tesseract_cmd))
                    if button is None and not special_hints[1]:
                        level_complete = True
                        break
                # Classify crimson tiles before trusting a cached regular
                # board. Even disconnected completed columns are event evidence.
                boxes = observation.read("red.boxes",lambda: red_boxes(frame)) if early_event is None else []
                crimson = len(boxes) >= 3
                # A numbered board normally needs no timer OCR. A new/unknown
                # screen with a timer, even before any red tiles fill, does.
                timed = (observation.read("red.timer",lambda: red_timer(frame,args.tesseract_cmd))
                         if early_event is None and not crimson and not verified_regular and not drop_session.active else False)
                red_hint = crimson or timed
                # Expiry can leave a red/dark countdown instead of its
                # usual blue badge. Even unreadable timer text is safe
                # to investigate, but not enough to classify a puzzle:
                # the expanded lattice must match the complete catalog.
                light_bootstrap = None
                # A nearly solved grid can have too few white tiles to pass
                # the blank-board hint. Probe it on resume and after a missed
                # catalog pass before falling back to expensive grid searches.
                recover_catalog = (perpetual and attempt==0 and bool(entries)
                                   and (not automatic_rescan or session.stage>=5))
                if (early_event is None and not crimson and (not verified_regular or recover_catalog)
                        and not drop_session.active
                        and (red_state.identity is None or red_state.reference is None)
                        and (recover_catalog or timed or star_rush_badge_hint(frame)
                             or white_board_hint(frame) or opened_level_hint is not None)):
                    light_bootstrap = read_catalog_board(boxes)
                red = light_bootstrap[0] if light_bootstrap is not None else (early_event if early_event is not None else (
                       observation.read("red",lambda: red_layout(
                           frame,boxes=boxes,timed=timed,tesseract_cmd=args.tesseract_cmd))
                       if red_hint or (not drop_session.active and not verified_regular) else None))
                if light_bootstrap is not None:
                    red,light_level,light_wheel=light_bootstrap
                    if red_state.identity is not None and red_state.reference is None:
                        red_state.reset()
                    red_hint=True
                if red_state.layout is not None and early_event is None:
                    red = red_state.stabilize(frame,red,observation.image,_same_play_surface)
                if red is not None or red_hint:
                    # A positive event signal beats stale regular and Word
                    # Drop latches. An incomplete lattice is not a green grid.
                    verified_regular = retained_recovery = False
                    if drop_session.active:
                        drop_session.reset()
                        args._drop_session_active = False
                        drop_reference,cached_drop_wheel = None,[]
                        drop_entry_blocked = args._drop_entry_blocked = True
                    if red_state.identity is None:
                        # A numbered board can turn orange after a valid swipe.
                        # Preserve its confirmed opening number across the
                        # color-specific verifier handoff.
                        if bank_first_state.level is not None and bank_first_state.reference is not None and _same_play_surface(
                                bank_first_state.reference,observation.image,bank_first_state.wheel,None):
                            opened_level_hint=bank_first_state.level
                            if (red is not None and exact_catalog_entry(entries,opened_level_hint,bank_first_state.wheel)
                                    and valid_wheel_ring([g.center for g in bank_first_state.wheel],observation.image.shape)):
                                # The bank just measured this exact wheel.
                                # Carry it across the palette change only
                                # after comparing the live wheel and board.
                                # Red confirmation still needs new faces.
                                red_state.wheel=list(bank_first_state.wheel)
                                red_state.reference=observation.image
                                red_state.level=opened_level_hint
                                red_state.require_level=True
                                red_state.level_checked=True
                                print(f"Catalog handoff: retained verified LEVEL {opened_level_hint} and wheel; skipping redundant OCR.",flush=True)
                        bank_first_state.reset()
                        wheel_recovery_state.reset()
                        geometry_history.reset()
                        if light_bootstrap is not None:
                            # The verified physical grid and wheel supersede
                            # a guessed palette or unreadable level heading.
                            red_state.wheel=list(light_wheel)
                            red_state.reference=observation.image
                            red_state.level=opened_level_hint=light_level
                            red_state.require_level=red_state.level_checked=True
                            print(f"Catalog bootstrap: LEVEL {light_level} | "
                                  f"{len(red.tiles)} tiles, {len(red.slots)} exact slots; BANK ONLY.",flush=True)
                    if red is not None:
                        red_missing_scans = 0
                        expected_next = transition_since = None
                        transition_confirmed = False
                        if red_state.identity is None:
                            print("Red crossword detected; using decoration-aware tile verification.",flush=True)
                        if any(not t.filled for t in red.tiles.values()):
                            progressed, frame = play_red_crossword(
                                native,frame,red,red_state,
                                guard=lambda:hotkeys.guard(stop),tesseract_cmd=args.tesseract_cmd,
                                to_bgr=pil_to_bgr,same_surface=_same_play_surface,
                                build_path=build_wheel_path,lexicon=lexicon,entries=entries,
                                wheel_cache=wheel_cache,batch_limit=8 if perpetual else 1,
                                level_hint=opened_level_hint,
                            )
                            if (control and control.record and red_state.level == control.level
                                    and red_state.reference is not None and red_state.wheel
                                    and red_state.scan and red_state.scan.bank_status=="matched"):
                                control.remember(red_state.reference,red_state.wheel)
                            red_candidate_sent = red_state.last_candidate_sent
                            # Late tiles from the previous swipe invalidate
                            # ranking, but don't warrant a failure backoff.
                            made_progress = made_progress or progressed or red_state.board_advanced
                            red_state.idle_scans = (0 if progressed or red_state.board_advanced
                                                    else red_state.idle_scans + 1)
                            DIAGNOSTICS.mkdir(parents=True,exist_ok=True)
                            if not progressed and not red_state.board_advanced:
                                frame.save(DIAGNOSTICS/"red_crossword_wait.png")
                                (DIAGNOSTICS/"red_crossword_wait.json").write_text(
                                    json.dumps(red_state.diagnostics(), indent=2), encoding="utf-8")
                            exhausted = red_state.bank_stall_scans>=3 or red_state.idle_scans>=6
                            level_complete = True
                            break
                    # On an obscured event or a fully filled grid, only an
                    # independently recognized result/home control can advance.
                    known_navigation = (observation.read("completion",lambda: completion_level(frame,args.tesseract_cmd)) is not None
                        or observation.read("home",lambda: detect_level_button(observation.image,tesseract_cmd=args.tesseract_cmd)) is not None)
                    if not known_navigation:
                        if (red is not None and perpetual and session.stage>=20 and
                                try_last_unseen(native,frame,red,red_state,
                                    guard=lambda:hotkeys.guard(stop),to_bgr=pil_to_bgr,
                                    same_surface=_same_play_surface,build_path=build_wheel_path,
                                    tesseract_cmd=args.tesseract_cmd)):
                            level_complete = True
                            break
                        if red is None:
                            red_missing_scans += 1
                            DIAGNOSTICS.mkdir(parents=True,exist_ok=True)
                            frame.save(DIAGNOSTICS/"red_crossword_wait.png")
                            (DIAGNOSTICS/"red_crossword_wait.json").write_text(json.dumps({
                                "wait_reason":"event hint without a measured crossword",
                                "opened_level":opened_level_hint,
                                "timer_detected":timed,
                                "colored_square_seeds":len(boxes),
                                "missing_lattice_scans":red_missing_scans,
                            },indent=2),encoding="utf-8")
                            print(f"Event hint only: timer={timed}, colored seeds={len(boxes)}, "
                                  f"no measured lattice ({red_missing_scans}/6).",flush=True)
                            # Weak color hints can hide a post-level dialog
                            # indefinitely. Give verified popup routing a turn
                            # before escalating, without guessing a tap.
                            if perpetual and red_missing_scans in (3,6) and not timed:
                                frame = clear_popups(native,frame,guard=lambda:hotkeys.guard(stop),
                                    tesseract_cmd=args.tesseract_cmd,retry_state=popup_retry)
                            exhausted = red_missing_scans>=6
                        level_complete = True
                        break
                    red_state.reset()
                    red_missing_scans = 0
                elif red_state.identity is not None:
                    # An animation can hide red tiles for a frame. Preserve
                    # the event's retry state until a new screen is proven
                    # or repeated misses make the old lattice implausible.
                    red_missing_scans += 1
                    known_navigation = (observation.read("completion", lambda: completion_level(frame,args.tesseract_cmd)) is not None
                        or observation.read("home", lambda: detect_level_button(observation.image,tesseract_cmd=args.tesseract_cmd)) is not None)
                    if not known_navigation and red_missing_scans <= 2:
                        level_complete = True
                        break
                    red_state.reset()
                    red_missing_scans = 0
                # A failed grid may still be a perfectly usable wheel.
                # Resume its bounded candidate queue on the same physical
                # board without restarting OCR, including on automatic scans.
                if retained_recovery:
                    if wheel_recovery_state.needs_recheck():
                        recheck_recovery_wheel(
                            wheel_recovery_state,observation.image,entries,lexicon,drop_frequencies,
                            tesseract_cmd=args.tesseract_cmd,
                        )
                    if not wheel_recovery_state.pending():
                        # The last accepted word may still be animating.
                        # Allow a short navigation grace period before pausing.
                        if wheel_recovery_state.exhausted_at is None:
                            wheel_recovery_state.exhausted_at = time.monotonic()
                        result_level = observation.read("completion", lambda: completion_level(frame,args.tesseract_cmd))
                        if result_level is not None:
                            wheel_recovery_state.completed = True
                            wheel_recovery_state.level = result_level
                            expected_next = result_level + 1
                            transition_confirmed = True
                            level_complete = True
                            break
                        if time.monotonic()-wheel_recovery_state.exhausted_at < 2.0:
                            wait_for_recovery(.20,lambda:hotkeys.guard(stop))
                            level_complete = True
                            break
                        print("Wheel recovery exhausted legal candidates on the same board. "
                              "Saved diagnostics. Rechecking board.",flush=True)
                        DIAGNOSTICS.mkdir(parents=True,exist_ok=True)
                        frame.save(DIAGNOSTICS / "wheel_recovery_exhausted.png")
                        (DIAGNOSTICS / "wheel_recovery_exhausted.json").write_text(json.dumps({
                            "wheel":wheel_recovery_state.letters,
                            "attempted":wheel_recovery_state.attempts,
                            "confirmed":sorted(wheel_recovery_state.confirmed),
                            "visible_completed":sorted(wheel_recovery_state.observed),
                        },indent=2),encoding="utf-8")
                        exhausted = True
                        level_complete = True
                        break
                    probe_frame = frame
                    handled, progressed, frame = play_wheel_recovery(
                        native,frame,wheel_recovery_state,
                        guard=lambda:hotkeys.guard(stop),tesseract_cmd=args.tesseract_cmd,
                        to_bgr=pil_to_bgr,same_surface=_same_play_surface,
                        build_path=build_wheel_path,completion_level=completion_level,
                    )
                    retain_solver_history(wheel_recovery_state)
                    made_progress = made_progress or progressed
                    if handled or frame is not probe_frame:
                        if wheel_recovery_state.completed:
                            expected_next = wheel_recovery_state.level + 1
                            transition_confirmed = True
                        level_complete = True
                        break
                # A positive, expected next-level button is a much cheaper
                # state transition than special/header/completion OCR. Do not
                # shortcut active specials or a potentially covering popup.
                fast_nav_probed = bool(perpetual and attempt == 0
                                       and expected_next is not None and not drop_session.active)
                fast_home_button = (observation.read("home", lambda: detect_level_button(observation.image,tesseract_cmd=args.tesseract_cmd))
                                    if fast_nav_probed else None)
                fast_home = (fast_home_button is not None
                             and fast_home_button.level == expected_next)
                # Special puzzles have no crossword. Route them before
                # normal completion, popup and grid detection.
                if perpetual and attempt == 0 and not verified_regular and not fast_home:
                    counter_hint, _ = special_hints
                    # OCR is cheap compared with crossword reconstruction and
                    # lets a process started mid-puzzle recover the special mode.
                    probe_drop = should_probe_word_drop(
                        drop_session, counter_hint, recovery_streak,
                        initial_scan=first_scan,
                    )
                    first_scan = False
                    count = (word_drop_count(frame, args.tesseract_cmd)
                             if probe_drop else None)
                    if count is not None and not drop_session.active:
                        # A counter alone can be an OCR coincidence. On a
                        # fresh scan require a real playable ring as well;
                        # an explicitly opened bonus already owns the screen.
                        if count <= 0:
                            count = None
                        else:
                            current_drop = observation.image
                            candidate = read_drop_wheel(frame,args.tesseract_cmd)
                            if not valid_drop_wheel(candidate,frame):
                                candidate = observation.read("wheel.strict", lambda: detect_wheel_letters(
                                    current_drop,tesseract_cmd=args.tesseract_cmd,cache=wheel_cache,require_ring=True))
                            if (valid_drop_wheel(candidate,frame)
                                    and observation.read("level", lambda: detect_level(observation.image,tesseract_cmd=args.tesseract_cmd)) is None):
                                drop_reference,cached_drop_wheel = current_drop,candidate
                            else:
                                count = None
                    if count is not None:
                        drop_session.active = True
                        args._drop_session_active = True
                        if count > 0:
                            current_drop = observation.image
                            if (drop_reference is not None and cached_drop_wheel
                                    and _same_play_surface(drop_reference, current_drop,
                                                           cached_drop_wheel, None)):
                                wheel_drop = cached_drop_wheel
                            else:
                                wheel_drop = read_drop_wheel(frame, args.tesseract_cmd)
                                if not wheel_drop:
                                    wheel_drop = detect_wheel_letters(
                                        current_drop, tesseract_cmd=args.tesseract_cmd
                                    )
                                if valid_drop_wheel(wheel_drop, frame):
                                    drop_reference, cached_drop_wheel = current_drop, wheel_drop
                            if valid_drop_wheel(wheel_drop, frame):
                                letters = "".join(sorted(g.letter for g in wheel_drop))
                                # A slow animation can lower the counter after
                                # the post-swipe verification deadline.
                                if (control and letters == drop_session.letters
                                        and drop_session.count is not None and count < drop_session.count):
                                    made_progress = True
                                drop_session.observe(letters, count)
                                candidates = drop_candidates(
                                    lexicon, letters, drop_frequencies, drop_session.attempted
                                )
                                if candidates:
                                    word = candidates[0]
                                    # Validate against a fresh capture, but do not
                                    # reject the swipe merely because animated pixels
                                    # made a whole-frame surface correlation fail.
                                    before = native.capture()
                                    before_count = word_drop_count(before, args.tesseract_cmd)
                                    if before_count != count:
                                        print(
                                            f"Word Drop pre-swipe counter changed "
                                            f"(expected {count}, detected {before_count}); refreshing.",
                                            flush=True,
                                        )
                                        if before_count is not None and before_count < count:
                                            drop_session.count = before_count
                                            made_progress = True
                                    else:
                                        before_bgr = pil_to_bgr(before)
                                        if _same_play_surface(current_drop,before_bgr,wheel_drop,None):
                                            # The independently rechecked counter and unchanged
                                            # glyph patches allow safe reuse without OCRing 7 letters again.
                                            fresh_wheel = wheel_drop
                                        else:
                                            fresh_wheel = read_drop_wheel(before, args.tesseract_cmd)
                                            if not valid_drop_wheel(fresh_wheel, before):
                                                fresh_wheel = detect_wheel_letters(
                                                    before_bgr, tesseract_cmd=args.tesseract_cmd
                                                )
                                        if not drop_wheel_matches(fresh_wheel, before, letters):
                                            fresh_letters = (
                                                "".join(sorted(g.letter for g in fresh_wheel))
                                                if valid_drop_wheel(fresh_wheel, before) else "unreadable"
                                            )
                                            print(
                                                f"Word Drop pre-swipe wheel mismatch "
                                                f"(expected {letters}, detected {fresh_letters}); refreshing.",
                                                flush=True,
                                            )
                                            drop_reference, cached_drop_wheel = None, []
                                        else:
                                            wheel_drop = fresh_wheel
                                            drop_reference = pil_to_bgr(before)
                                            cached_drop_wheel = fresh_wheel
                                            drop_session.attempted.add(word)
                                            print(
                                                f"Word Drop: {count} words left | trying {word} "
                                                f"from {letters}.",
                                                flush=True,
                                            )
                                            native.swipe_points(
                                                before, build_wheel_path(word, wheel_drop),
                                                guard=lambda: hotkeys.guard(stop)
                                            )
                                            drop_candidate_sent = True
                                            # Recheck the counter before the next candidate anyway.
                                            # Don't spend six seconds on every rejected dictionary word.
                                            deadline = time.monotonic() + 2.5
                                            while time.monotonic() < deadline:
                                                hotkeys.guard(stop)
                                                after = native.capture()
                                                remaining = word_drop_count(after, args.tesseract_cmd)
                                                if remaining is not None and remaining < count:
                                                    drop_session.count = remaining
                                                    made_progress = True
                                                    print(f"Word Drop confirmed {word}; {remaining} left.", flush=True)
                                                    break
                                                if remaining is None and detect_level_button(
                                                    pil_to_bgr(after), tesseract_cmd=args.tesseract_cmd
                                                ) is not None:
                                                    made_progress = True
                                                    print("Word Drop returned to numbered levels.", flush=True)
                                                    break
                                                time.sleep(.25)
                                else:
                                    print("Word Drop: all wheel candidates tried; waiting for a changed board.", flush=True)
                            else:
                                print("Word Drop wheel incomplete; refreshing scan.", flush=True)
                        else:
                            drop_session.count = 0
                            print("Word Drop: zero words left; waiting for results.", flush=True)
                            cleared = clear_popups(
                                native,frame,guard=lambda:hotkeys.guard(stop),
                                tesseract_cmd=args.tesseract_cmd,retry_state=popup_retry,
                            )
                            if cleared is not frame:
                                frame = cleared
                                made_progress = True
                        level_complete = True
                        break

                    if drop_session.active:
                        # A missing counter during an animation/result screen
                        # is not evidence that the board became a crossword.
                        finished_drop = observation.read("completion", lambda: completion_level(frame,args.tesseract_cmd))
                        home_button = observation.read("home", lambda: detect_level_button(observation.image,tesseract_cmd=args.tesseract_cmd))
                        # Reconnects or a manual exit can lead straight to a
                        # regular numbered board without showing the home button.
                        # Positive numbered-level OCR releases stale special mode;
                        # a missing counter alone never does.
                        regular_level = (observation.read("level", lambda: detect_level(observation.image,tesseract_cmd=args.tesseract_cmd))
                                         if finished_drop is None and home_button is None else None)
                        if finished_drop is None and home_button is None and regular_level is None:
                            if observation.read("red", lambda: red_layout(frame,tesseract_cmd=args.tesseract_cmd)) is not None:
                                drop_session.reset()
                                args._drop_session_active = False
                                drop_reference,cached_drop_wheel = None,[]
                                drop_entry_blocked = args._drop_entry_blocked = True
                                print("Crimson crossword recognized; leaving Word Drop mode.",flush=True)
                                level_complete = made_progress = True
                                break
                            cleared = clear_popups(
                                native,frame,guard=lambda:hotkeys.guard(stop),
                                tesseract_cmd=args.tesseract_cmd,retry_state=popup_retry,
                            )
                            if cleared is not frame:
                                frame = cleared
                                made_progress = True
                                level_complete = True
                                break
                            DIAGNOSTICS.mkdir(parents=True,exist_ok=True)
                            frame.save(DIAGNOSTICS / "word_drop_state_wait.png")
                            print("Word Drop is still active but WORDS LEFT is temporarily unreadable; skipping crossword detection and rescanning.",flush=True)
                            level_complete = True
                            break
                        drop_session.reset()
                        args._drop_session_active = False
                        drop_reference,cached_drop_wheel = None,[]
                        drop_entry_blocked = args._drop_entry_blocked = regular_level is None
                        if regular_level is not None:
                            print(f"Numbered Level {regular_level} recognized; leaving Word Drop mode.", flush=True)

                finished = None if verified_regular or fast_home else observation.read("completion", lambda: completion_level(frame,args.tesseract_cmd))
                home_probe_done = bool(perpetual and attempt == 0 and finished is None and not verified_regular)
                home_button = ((fast_home_button if fast_nav_probed else
                                observation.read("home", lambda: detect_level_button(observation.image,tesseract_cmd=args.tesseract_cmd)))
                               if home_probe_done else None)
                if (bank_first_enabled and bank_first_state.fallback_reason is None
                        and attempt == 0 and finished is None
                        and home_button is None and expected_next is None):
                    probe_frame = frame
                    handled, progressed, frame = play_bank_first(
                        native, frame, entries, bank_first_state,
                        guard=lambda: hotkeys.guard(stop), tesseract_cmd=args.tesseract_cmd,
                        to_bgr=pil_to_bgr, same_surface=_same_play_surface,
                        build_path=build_wheel_path, completion_level=completion_level,
                        opened_level=opened_level_hint, wheel_cache=wheel_cache,
                        previously_confirmed=geometry_history.matching(observation.image,_same_play_surface),
                        observation=observation,
                        previously_attempted=geometry_history.matching_attempts(observation.image,_same_play_surface),
                        previous_attempt_wheel=geometry_history.wheel,
                    )
                    if handled or progressed or frame is not probe_frame:
                        if bank_first_state.level is not None and bank_first_state.entry is not None:
                            opened_level_hint = bank_first_state.level
                        retain_solver_history(bank_first_state)
                    made_progress = made_progress or progressed
                    if handled:
                        if bank_navigation_ready(bank_first_state,pil_to_bgr(frame),_same_play_surface):
                            expected_next = bank_first_state.level + 1
                            transition_confirmed = bank_first_state.completed
                        level_complete = True
                        break
                    if frame is not probe_frame:
                        # A swipe/capture may reveal a result, popup or special.
                        # Only the new frame's router may decide what to do next.
                        level_complete = True
                        made_progress = made_progress or progressed
                        break
                if expected_next is not None and finished is None and home_button is None:
                    # Never reconstruct a disappearing crossword on every
                    # transition frame. Poll fast, with occasional popup OCR.
                    elapsed = time.monotonic() - (transition_since or time.monotonic())
                    if elapsed < 12:
                        if elapsed >= 1.5 and time.monotonic()-last_transition_popup >= 2:
                            frame = clear_popups(native,frame,guard=lambda:hotkeys.guard(stop),
                                                 tesseract_cmd=args.tesseract_cmd,retry_state=popup_retry)
                            last_transition_popup = time.monotonic()
                        if transition_confirmed:
                            quick_until = time.monotonic() + 1.25
                        level_complete = True
                        break
                    if transition_confirmed:
                        # A positively recognized results screen is not a
                        # speculative completion. Never abandon navigation
                        # and manufacture a crossword out of the home scene.
                        next_heading=observation.read("level", lambda: detect_level(observation.image,tesseract_cmd=args.tesseract_cmd))
                        if next_heading == expected_next:
                            candidate=detect_wheel_letters(
                                observation.image,tesseract_cmd=args.tesseract_cmd,
                                cache=wheel_cache,require_ring=True)
                            if valid_wheel_ring([g.center for g in candidate],observation.image.shape):
                                opened_level_hint=expected_next
                                print(f"Level {expected_next} already open; verified letter wheel.",flush=True)
                                expected_next = transition_since = None
                                transition_confirmed = False
                                drop_entry_blocked = False
                                args._drop_entry_blocked = False
                                bank_first_state.reset()
                                wheel_recovery_state.reset()
                                geometry_history.reset()
                                popup_retry.reset()
                        if expected_next is not None:
                            DIAGNOSTICS.mkdir(parents=True,exist_ok=True)
                            frame.save(DIAGNOSTICS/"navigation_wait.png")
                            if time.monotonic()-last_transition_popup >= 2:
                                clear_popups(native,frame,guard=lambda:hotkeys.guard(stop),
                                             tesseract_cmd=args.tesseract_cmd,retry_state=popup_retry)
                                last_transition_popup = time.monotonic()
                                print(f"Level {expected_next-1} confirmed complete; waiting for the next verified control.",flush=True)
                            quick_until = time.monotonic() + 1.25
                            level_complete=True
                            break
                    else:
                        # Only a speculative catalog completion may fall back
                        # to a still-open puzzle. The wheel gate validates it.
                        print("Transition timeout; checking whether puzzle is still active.",flush=True)
                        expected_next = transition_since = None
                        transition_confirmed = False
                        bank_first_state.defer_to_geometry("next-level transition timed out")
                if finished is None and home_button is None and attempt == 0 and not verified_regular:
                    cleared = clear_popups(native, frame, guard=lambda: hotkeys.guard(stop),
                                           tesseract_cmd=args.tesseract_cmd,retry_state=popup_retry)
                    if cleared is not frame:
                        made_progress = level_complete = True
                        break
                if finished is not None:
                    frame = advance_results(finished)
                    level_complete = True
                    break
                elif attempt == 0 and automatic_rescan and not verified_regular:
                    button = home_button if home_probe_done else observation.read("home", lambda: detect_level_button(observation.image,tesseract_cmd=args.tesseract_cmd))
                    home_probe_done, home_button = True, button
                    if (button is not None and expected_next is not None
                            and button.level != expected_next):
                        print(f"Unexpected LEVEL {button.level}; waiting for LEVEL {expected_next}.", flush=True)
                        level_complete = True
                        break
                    if button is not None and not perpetual and button.level != expected_next:
                        print(f"Next level button: LEVEL {button.level}. Press F12 to open.", flush=True)
                        level_complete = True
                        break
                if (attempt == 0 or finished is not None) and not verified_regular:
                    probe_frame = frame
                    frame, opened_level = open_level_if_visible(
                        native, frame, guard=lambda: hotkeys.guard(stop),
                        tesseract_cmd=args.tesseract_cmd, button=home_button,
                        already_scanned=home_probe_done,retry_state=home_input_retry,
                    )
                    if finished is not None and opened_level is None:
                        print("Next level button changed. Press F12 to rescan.", flush=True)
                        level_complete = True
                        break
                    if opened_level is None and frame is not probe_frame:
                        level_complete = True
                        break
                    if opened_level is not None:
                        if transition_since is not None:
                            print(f"Transition to Level {opened_level}: {time.monotonic()-transition_since:.2f}s.",flush=True)
                        expected_next = transition_since = None
                        transition_confirmed = False
                        # The next regular puzzle permits a NEW bonus later;
                        # don't permanently suppress every Word Drop in the session.
                        drop_entry_blocked = False
                        args._drop_entry_blocked = False
                        active_signature = None
                        active_answer_bank = None
                        active_completed_words.clear()
                        verified_words.clear()
                        attempted_words.clear()
                        made_progress = True
                        print(f"Level {opened_level} opened; checking answer bank.", flush=True)
                        bank_first_state.reset()
                        wheel_recovery_state.reset()
                        geometry_history.reset()
                        popup_retry.reset()
                        numbered = NumberedQueue()
                        opened_level_hint = opened_level
                        if control:
                            control.opening(opened_level)
                        red_state.reset()
                        if perpetual:
                            level_complete = True
                            break
                        observation = FrameObservation(frame,pil_to_bgr)
                if (bank_first_enabled and bank_first_state.entry is not None
                        and bank_first_state.fallback_reason is None):
                    # One transient recovery scan is allowed. The next
                    # no-progress scan or exhausted retry budget hands off.
                    print("Bank-first: waiting briefly for matched level to stabilize.", flush=True)
                    DIAGNOSTICS.mkdir(parents=True,exist_ok=True)
                    frame.save(DIAGNOSTICS / "bank_first_wait.png")
                    level_complete = True
                    break
                DIAGNOSTICS.mkdir(parents=True, exist_ok=True)
                current_path = DIAGNOSTICS / "current.png"
                frame.save(current_path)
                try:
                    report, layout, wheel = analyze_image(
                        observation.image,
                        dictionary_path,
                        max_solutions=(min(1000, args.max_solutions * 2 ** min(recovery_streak, 4))
                                       if perpetual else args.max_solutions),
                        tesseract_cmd=args.tesseract_cmd,
                        debug_image=DIAGNOSTICS / "last_detection.png",
                        lexicon=lexicon,
                        answer_bank_path=args.answer_bank,
                        answer_bank_override=active_answer_bank,
                        excluded_answers=(geometry_history.matching(observation.image,_same_play_surface)
                                          if perpetual else verified_words), wheel_cache=wheel_cache,
                        opened_level_hint=opened_level_hint,require_complete_wheel=True,
                        observation=observation,
                    )
                    # A catalog-covered numbered level is not an unknown
                    # dictionary puzzle just because its wheel OCR changed.
                    # Use an independently verified wheel or wait for a fresh
                    # screen; never submit a solution calculated with bad glyphs.
                    catalog_level=opened_level_hint or report.get("level")
                    if (bank_first_enabled and opened_level_hint is not None
                            and valid_wheel_ring([g.center for g in wheel], observation.image.shape)
                            and not exact_catalog_entry(entries, catalog_level, wheel)):
                        heading = observation.read("level", lambda: detect_level(
                            observation.image, tesseract_cmd=args.tesseract_cmd))
                        if heading is not None and exact_catalog_entry(entries, heading, wheel):
                            print(f"Recovery: corrected LEVEL {catalog_level} to {heading} from heading and wheel.", flush=True)
                            opened_level_hint = heading
                            bank_first_state.reset()
                            wheel_recovery_state.reset()
                            geometry_history.reset()
                            active_signature = active_answer_bank = None
                            active_completed_words.clear()
                            verified_words.clear()
                            attempted_words.clear()
                            level_complete = True
                            break
                    if (bank_first_enabled and catalog_level is not None
                            and entries_for_level(entries,catalog_level)):
                        catalog_entry=exact_catalog_entry(entries,catalog_level,wheel)
                        if catalog_entry is None:
                            corrected=verify_catalog_recovery_wheel(
                                observation.image,wheel,entries,catalog_level,
                                bank=bank_first_state,same_surface=_same_play_surface,
                                tesseract_cmd=args.tesseract_cmd)
                            if corrected is None:
                                print(f"LEVEL {catalog_level}: catalog wheel mismatch; "
                                      "rechecking without dictionary guesses.",flush=True)
                                level_complete=True
                                break
                            wheel=corrected
                            catalog_entry=exact_catalog_entry(entries,catalog_level,wheel)
                            report=dict(report,solutions=[],answer_bank_match=None,
                                        letters="".join(sorted(g.letter for g in wheel)))
                        matched=report.get("answer_bank_match")
                        if (matched is None or matched.get("level")!=catalog_level
                                or set(matched.get("answers",()))!=set(catalog_entry["answers"])):
                            # No valid catalog placement: use the verified
                            # catalog queue, not a dictionary solution even
                            # if a damaged grid appears internally consistent.
                            report=dict(report,solutions=[],answer_bank_match=None)
                    # The regular scan may have read a better wheel than the
                    # initial bank-first probe. Reuse those observations once
                    # rather than rebuilding the same unsatisfiable grid.
                    if (not report["solutions"] and bank_first_enabled
                            and bank_first_state.entry is None
                            and bank_first_state.fallback_reason is None):
                        handled, progressed, latest = play_bank_first(
                            native, frame, entries, bank_first_state,
                            guard=lambda: hotkeys.guard(stop), tesseract_cmd=args.tesseract_cmd,
                            to_bgr=pil_to_bgr, same_surface=_same_play_surface,
                            build_path=build_wheel_path, completion_level=completion_level,
                            observed_layout=layout, observed_wheel=wheel, wheel_cache=wheel_cache,
                            opened_level=opened_level_hint,
                            previously_confirmed=geometry_history.matching(observation.image,_same_play_surface),
                            observation=observation,
                            previously_attempted=geometry_history.matching_attempts(observation.image,_same_play_surface,wheel),
                            previous_attempt_wheel=wheel,
                        )
                        if handled or progressed or latest is not frame:
                            retain_solver_history(bank_first_state)
                        made_progress = made_progress or progressed
                        if handled or progressed or latest is not frame:
                            if bank_navigation_ready(bank_first_state,pil_to_bgr(latest),_same_play_surface):
                                expected_next = bank_first_state.level + 1
                                transition_confirmed = bank_first_state.completed
                            level_complete = True
                            break
                    # If the catalog and intersection solver cannot explain
                    # a board or repeatedly fail to make progress, use the exact wheel and observed
                    # physical tile locations instead. Do not require a
                    # perfect catalog tile count or an impossible six-letter
                    # slot on a five-letter wheel.
                    if (bank_first_enabled and (not report["solutions"]
                            or not report.get("solutions_exhaustive",True)
                            or (bank_first_state.fallback_reason is not None
                                and not report.get("answer_bank_match"))
                            or recovery_streak >= 2)
                            and wheel_recovery_state.prepare(
                                observation.image,wheel,layout,entries,lexicon,
                                drop_frequencies,level=opened_level_hint or report.get("level"),
                                bank=bank_first_state, same_surface=_same_play_surface)):
                        wheel = wheel_recovery_state.wheel
                        board_image = observation.image
                        wheel_recovery_state.confirmed.update(
                            geometry_history.matching(board_image,_same_play_surface,wheel))
                        for word,count in geometry_history.matching_attempts(
                                board_image,_same_play_surface,wheel).items():
                            wheel_recovery_state.attempts[word] = max(
                                wheel_recovery_state.attempts.get(word,0),count)
                        handled, progressed, latest = play_wheel_recovery(
                            native,frame,wheel_recovery_state,
                            guard=lambda:hotkeys.guard(stop),tesseract_cmd=args.tesseract_cmd,
                            to_bgr=pil_to_bgr,same_surface=_same_play_surface,
                            build_path=build_wheel_path,completion_level=completion_level,
                        )
                        retain_solver_history(wheel_recovery_state)
                        made_progress = made_progress or progressed
                        if handled or latest is not frame:
                            if wheel_recovery_state.completed:
                                expected_next = wheel_recovery_state.level + 1
                                transition_confirmed = True
                            level_complete = True
                            break
                    if not report["solutions"] and attempt < 2:
                        failed_scan = (
                            report.get("letters"),
                            tuple((t.get("row"),t.get("col"),t.get("filled"),t.get("letter"))
                                  for t in report.get("grid",{}).get("tiles",[])),
                            tuple(report.get("contradictions",[])),
                        )
                        if failed_scan == previous_failed_scan:
                            print("Same unresolved scan twice; avoiding a third identical OCR pass.",flush=True)
                            break
                        previous_failed_scan = failed_scan
                        print(
                            f"Crossword scan has no consistent fill; retrying fresh capture "
                            f"({attempt + 2}/3)...", flush=True,
                        )
                        time.sleep(.45)
                        continue
                    break
                except NoPlayableWheel:
                    if recovery_streak in (0,2):
                        print("No complete letter wheel; waiting for a puzzle or navigation control.",flush=True)
                        frame.save(DIAGNOSTICS/"navigation_wait.png")
                    level_complete = True
                    break
                except ValueError as exc:
                    # The board can disappear while the slow analysis is running.
                    if args.max_words == 0 and completion_level(native.capture(), args.tesseract_cmd):
                        rescan_next = True
                        level_complete = True
                        break
                    if "No connected crossword grid detected" not in str(exc):
                        raise
                    if active_answer_bank is not None:
                        all_answers = {
                            str(word).upper()
                            for word in active_answer_bank.get("answers", [])
                        }
                        accounted = active_completed_words | verified_words
                        if all_answers and all_answers.issubset(accounted):
                            print(
                                "All known answers for "
                                f"Level {active_answer_bank.get('level')} are accounted for. "
                                "Waiting for the next puzzle.",
                                flush=True,
                            )
                            expected_next = catalog_next_level(active_answer_bank,accounted)
                            level_complete = True
                            break
                    if attempt < 2:
                        print(
                            f"Crossword grid not stable yet; retrying capture "
                            f"({attempt + 2}/3)...",
                            flush=True,
                        )
                        time.sleep(0.40)
                        continue
                    raise
            if level_complete:
                active_signature = None
                active_answer_bank = None
                active_completed_words.clear()
                verified_words.clear()
                continue
            if report is None or layout is None or wheel is None:
                raise RuntimeError("Board analysis did not produce a result after retries.")

            if report["solutions"]:
                wheel_recovery_state.reset()
            matched_bank = report.get("answer_bank_match")
            if matched_bank is not None:
                retry_lost_match = True
                if (
                    active_answer_bank is None
                    or matched_bank.get("id") != active_answer_bank.get("id")
                ):
                    verified_words.clear()
                    remaining_in_signature = {
                        str(word).upper()
                        for word in matched_bank.get(
                            "remaining_answers", matched_bank.get("answers", [])
                        )
                    }
                    all_in_signature = {
                        str(word).upper() for word in matched_bank.get("answers", [])
                    }
                    active_completed_words = (
                        completed_slot_words(layout)
                        | (all_in_signature - remaining_in_signature)
                    )
                    active_signature = None
                active_answer_bank = matched_bank
            elif active_answer_bank is not None:
                if sorted(active_answer_bank.get("wheel", "")) == sorted(report["letters"]):
                    # Never discard confirmed words and switch to dictionary
                    # guesses on a transient geometry change.
                    if automatic_rescan and retry_lost_match:
                        print("Board changed during animation. Retrying with confirmed words.", flush=True)
                        retry_lost_match = False
                        time.sleep(.4)
                        rescan_next = True
                    else:
                        print("Known board still unclear. Keeping confirmed words."
                              + (" Retrying automatically." if perpetual else " Press F12 to retry."), flush=True)
                    continue
                active_answer_bank = None
                active_completed_words.clear()
                verified_words.clear()
                active_signature = None

            timings = report.get("timings", {})
            print(
                "Startup timing: frame "
                f"{capture_seconds:.2f}s | grid {timings.get('grid', 0):.2f}s | "
                f"fixed letters {timings.get('fixed_letters', 0):.2f}s | "
                f"wheel {timings.get('wheel', 0):.2f}s | "
                f"solver {timings.get('solver', 0):.2f}s | "
                f"level {timings.get('level', 0):.2f}s | "
                f"total analysis {timings.get('total', 0):.2f}s | "
                f"end-to-end {time.perf_counter()-capture_started:.2f}s | "
                f"shared vision reads {observation.hits}.",
                flush=True,
            )
            print(
                f"Level {report['level'] if report['level'] is not None else '?'} | "
                f"wheel {' '.join(report['letters'])} | {layout.occupied_count} tiles | "
                + ", ".join(f"{slot.slot_id}:{slot.length}" for slot in layout.slots),
                flush=True,
            )
            if report.get("answer_bank_match"):
                matched = report["answer_bank_match"]
                print(
                    f"Matched verified answer set: "
                    f"{'Level '+str(matched['level']) if matched.get('level') is not None else 'levels '+str(matched.get('possible_levels', []))} "
                    f"({matched.get('pack')}).",
                    flush=True,
                )

            if report.get("wheel_correction"):
                old, new = report["wheel_correction"]
                print(f"Wheel OCR recovery: {old} -> {new} using catalog and geometry.", flush=True)
            if report.get("restored_missing_tile") is not None:
                row, col = report["restored_missing_tile"]
                print(f"Recovered missing crossword tile r{row}c{col} from catalog and screen.", flush=True)
            for row, col in report.get("removed_extra_tiles", []):
                print(f"Ignored false crossword tile r{row}c{col}.", flush=True)
            for correction in report.get("ocr_corrections", []):
                print(
                    f"Fixed-letter OCR recovery: r{correction['row']}c{correction['col']} "
                    f"{correction['before']} -> {correction['after']} "
                    "(all complete crossword solutions agree).",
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
                print("Wheel centers: " + ", ".join(
                    f"{g.letter}@{g.center}" for g in wheel
                ), flush=True)
                print("No complete crossword solution. " + " | ".join(report["contradictions"]), flush=True)
                detected_cells = " ".join(
                    f"r{cell.row}c{cell.col}={tile.letter or '_'}"
                    + ("[green]" if tile.filled else "[pale]")
                    for cell, tile in sorted(layout.tiles.items())
                )
                detected_slots = " | ".join(
                    f"{slot.slot_id}="
                    + "".join(layout.tiles[cell].letter or "_" for cell in slot.cells)
                    for slot in layout.slots
                )
                print("Detected cells: " + detected_cells, flush=True)
                print("Detected slots: " + detected_slots, flush=True)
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
                if active_answer_bank is None:
                    verified_words.clear()

            exhaustive = report.get("solutions_exhaustive", True)
            if len(report["solutions"]) > 1:
                count_prefix = "" if exhaustive else "At least "
                cap_note = "" if exhaustive else " (search cap reached)"
                print(
                    f"{count_prefix}{len(report['solutions'])} possible fills{cap_note}.",
                    flush=True,
                )
            if not exhaustive:
                print(
                    "The solution search was capped. Partial word agreement is not safe "
                    "to swipe; no new word will be submitted.",
                    flush=True,
                )
                continue

            safe_words = consensus_words(report["solutions"])
            slot_options = word_slot_options(report["solutions"])
            filled_words = completed_slot_words(layout)
            already_filled = sorted(safe_words & filled_words)
            if already_filled:
                print(
                    "Already-filled answers: " + ", ".join(already_filled) + ".",
                    flush=True,
                )

            if perpetual:
                current_image = observation.image
                attempted_words = geometry_history.matching_attempts(current_image,_same_play_surface,wheel)
                verified_words.update(geometry_history.matching(current_image,_same_play_surface,wheel))
            record = None
            if perpetual and matched_bank and sorted(matched_bank.get("wheel","")) == sorted(report["letters"]):
                record = session.board(matched_bank.get("level"), matched_bank["wheel"], matched_bank["answers"])
                if record:
                    if control:
                        control.bind(matched_bank["level"],wheel,record)
                        control.enter(Phase.CROSS)
                    record.restore(attempted_words, verified_words)
            blocked = filled_words | active_completed_words | verified_words
            pending_words = eligible_words(
                safe_words, blocked, attempted_words if perpetual else {}
            )
            if perpetual and not pending_words and not matched_bank:
                # An exhaustive dictionary fill can be ambiguous. Try only
                # words that occur in at least one complete legal solution.
                # Every swipe still needs visual crossword confirmation.
                alternatives = set(slot_options)
                pending_words = eligible_words(alternatives, blocked, attempted_words)
                if pending_words:
                    print("Ambiguous dictionary fill; testing a constrained candidate.", flush=True)
                    pending_words = pending_words[:1]
            if not pending_words:
                unresolved = unresolved_slot_patterns(layout)
                if unresolved:
                    if matched_bank is None:
                        candidates = [
                            entry.get("level") for entry in entries_for_wheel(entries, report["letters"])
                        ]
                        reason = (f"Wheel found for levels {candidates}, but layout or letters differ."
                                  if candidates else "No entry for this wheel in the loaded file.")
                        diagnostic = DIAGNOSTICS / "unmatched_board.json"
                        diagnostic.write_text(json.dumps({
                            "level": report.get("level"), "letters": report["letters"],
                            "grid": report["grid"], "matching_wheel_levels": candidates,
                            "completed": sorted(filled_words),
                        }, indent=2), encoding="utf-8")
                        print(f"{reason} Saved {diagnostic}.", flush=True)
                    print(
                        "No unfilled answer is common to every valid solution. "
                        + ", ".join(
                            f"{slot_id} ({pattern})"
                            for slot_id, pattern in unresolved.items()
                        )
                        + ". Not advancing.",
                        flush=True,
                    )
                else:
                    print(
                        "All detected crossword entries are filled. "
                        + (" Waiting for the next level." if perpetual else
                           " Advance to the next level, then press F12."),
                        flush=True,
                    )
                continue

            slots_by_id = {slot.slot_id: slot for slot in layout.slots}
            submitted = 0
            reference = observation.image
            solutions = report["solutions"]
            queue = list(pending_words)
            while queue:
                word = queue.pop(0)
                hotkeys.guard(stop)
                possible_slot_ids = sorted(slot_options.get(word, set()))
                candidate_slots = [
                    slots_by_id[slot_id]
                    for slot_id in possible_slot_ids
                    if slot_id in slots_by_id
                    and not all(
                        layout.tiles[cell].filled
                        for cell in slots_by_id[slot_id].cells
                    )
                ]
                if not candidate_slots:
                    print(
                        f"{word} is a common answer but has no unfilled candidate slot. "
                        "Rescan required; not swiping.",
                        flush=True,
                    )
                    continue

                before = native.capture()
                before_bgr = pil_to_bgr(before)
                if (submitted or perpetual) and not _same_play_surface(reference, before_bgr, wheel, layout):
                    print("Wheel or board moved. Refreshing coordinates.", flush=True)
                    rescan_next = True
                    break
                path = build_wheel_path(word, wheel)
                route = " -> ".join(
                    f"{letter}@({point[0]},{point[1]})"
                    for letter, point in zip(word, path)
                )
                possible_labels = ", ".join(slot.slot_id for slot in candidate_slots)
                print(
                    f"Submitting {word}; possible slot(s): {possible_labels}.",
                    flush=True,
                )
                print(f"Wheel route: {route}.", flush=True)
                # Render the expensive full-screen diagnostic only on failure.
                DIAGNOSTICS.mkdir(parents=True, exist_ok=True)
                if perpetual:
                    attempted_words[word] = attempted_words.get(word, 0) + 1
                    geometry_history.merge(before_bgr,wheel,board_anchors(layout),
                                           verified_words,attempted_words,_same_play_surface)
                preview = native.swipe_points(before, path, guard=lambda: hotkeys.guard(stop),
                                    target=word, wheel=wheel,
                                    fast=perpetual and attempted_words.get(word) == 1)

                if record:
                    record.sent(word, attempted_words[word], preview)
                selection = PreviewCheck(native, word, preview)
                after, verification = wait_for_any_slot_confirmation(
                    native,
                    before,
                    before_bgr,
                    layout,
                    candidate_slots,
                    selection=selection,
                    timeout=5.0,
                    guard=lambda: hotkeys.guard(stop),
                )
                if record:
                    record.previews[word] = selection.verdict
                if verification.get("mode") == "red-handoff":
                    print("New red crossword tiles detected. Rechecking event board.",flush=True)
                    made_progress = True
                    rescan_next = perpetual
                    break
                if not verification["accepted"] or preview == "mismatch":
                    save_swipe_path(before_bgr,word,path,DIAGNOSTICS / "last_swipe_path.png")
                (DIAGNOSTICS / "last_verification.json").write_text(
                    json.dumps({"word": word, **verification}, indent=2),
                    encoding="utf-8",
                )
                if preview == "mismatch":
                    print("Selection differed from target. Refreshing crossword without credit.",flush=True)
                    rescan_next = perpetual
                    break
                if not verification["accepted"]:
                    # The last word can transition directly to the results screen.
                    finished = completion_level(after, args.tesseract_cmd)
                    if finished is not None:
                        print(f"Level {finished} complete after {word}.", flush=True)
                        if args.max_words == 0:
                            rescan_next = True
                            break
                        print("Press F12 to skip the results animation.", flush=True)
                        pending_words = []
                        break
                    if args.max_words == 0:
                        cleared = clear_popups(native, after, guard=lambda: hotkeys.guard(stop),
                                               tesseract_cmd=args.tesseract_cmd,retry_state=popup_retry)
                        if cleared is not after:
                            rescan_next = True
                            break
                    before.save(DIAGNOSTICS / "last_unverified_before.png")
                    after.save(DIAGNOSTICS / "last_unverified_after.png")
                    print(
                        f"{word} was not visually confirmed ({verification}). "
                        + ("Refreshing the board automatically." if perpetual else
                           "Paused to avoid sending more words; inspect diagnostics/."),
                        flush=True,
                    )
                    break

                verified_words.add(word)
                if record:
                    record.confirm(word)
                if perpetual:
                    geometry_history.remember(pil_to_bgr(after),wheel,layout,word,_same_play_surface)
                made_progress = True
                submitted += 1
                matched_slots = ", ".join(verification["matched_slot_ids"])
                print(
                    f"Confirmed {word} in slot {matched_slots}; "
                    f"{sum(result['changed_cells'] for result in verification['checks'].values())} "
                    "candidate-cell changes detected.",
                    flush=True,
                )
                if args.max_words == 0:
                    solutions = _record_fill(
                        layout, solutions, word, verification["matched_slot_ids"]
                    )
                    time.sleep(.15 if selection.verdict == "match" else .30)
                    hotkeys.guard(stop)
                    if solutions:
                        filled_words = completed_slot_words(layout)
                        slot_options = word_slot_options(solutions)
                        pending_words = eligible_words(
                            consensus_words(solutions),
                            filled_words | active_completed_words | verified_words,
                            attempted_words,
                        )
                        queue = list(pending_words)
                        if queue:
                            continue
                        if matched_bank:
                            expected_next = catalog_next_level(
                                matched_bank, filled_words | active_completed_words | verified_words
                            )
                    rescan_next = True
                    break
                if args.max_words > 0 and submitted >= args.max_words:
                    print(
                        f"Test limit reached ({args.max_words} confirmed word(s)). "
                        "Press F12 to rescan and continue.",
                        flush=True,
                    )
                    break

            if rescan_next:
                continue

            remaining_words = [
                word for word in pending_words
                if word not in verified_words and word not in filled_words
            ]
            if remaining_words:
                print(
                    "Still to enter: " + ", ".join(remaining_words)
                    + (". Rescanning automatically." if perpetual else ". Press F12 to rescan/continue."),
                    flush=True,
                )
            elif submitted:
                print(
                    "All remaining words from the current answer set were confirmed. "
                    + ("Verifying automatically." if perpetual else
                       "Press F12 to verify the updated board before advancing."),
                    flush=True,
                )

        except ConflictingBoard:
            if control:
                control.failure("conflicting board",frame,opened_hint=opened_level_hint)
            print("Screen conflicts with active level. Waiting for fresh evidence.",flush=True)
        except EntranceBlocked:
            control.failure("entrance blocked",frame,button_level=session.stalled_entrance)
            control.enter(Phase.WATCH)
            print("Entrance still blocked. Monitoring for a screen change.",flush=True)
        except PauseRequested:
            if control:
                control.pauses += 1
                control.enter(Phase.PAUSED)
            running = rescan_next = args._perpetual_active = False
            print("Paused. Any held touch was released. Press F12 to resume or Esc to exit.", flush=True)
        except StopRequested:
            running = rescan_next = False
            # The native session also sets stop when the screen service dies.
            # Preserve the active intent in that case for automatic reconnect.
            if not stop.is_set() or hotkeys.stopped():
                args._perpetual_active = False
            print("Stopped. Any held touch was released.", flush=True)
            return
        except NativeConnectionLost:
            running = False
            raise
        except Exception as exc:
            if control:
                control.failure("analysis exception",frame,error_type=type(exc).__name__,
                                functions=[f.name for f in traceback.extract_tb(exc.__traceback__)[-6:]])
            print(f"Puzzle analysis stopped safely: {exc}", flush=True)
            DIAGNOSTICS.mkdir(parents=True, exist_ok=True)
            try:
                (DIAGNOSTICS / "last_analysis_error.txt").write_text(
                    traceback.format_exc(), encoding="utf-8"
                )
                native.capture().save(DIAGNOSTICS / "last_analysis_error.png")
            except Exception:
                pass
            print("Inspect diagnostics/." + (" Retrying automatically." if perpetual else
                  " Correct the issue, then press F12 to retry."), flush=True)
        finally:
            if running and not stop.is_set():
                now = time.monotonic()
                if made_progress:
                    last_activity_at = now
                    session.progress()
                elapsed = now-last_activity_at
                # Keep the remaining idle budget across temporary misses.
                stage = 0 if queue_active else session.next_stage(elapsed, exhausted and not made_progress)
                if control and made_progress:
                    control.progress()
                if control and control.phase == Phase.WATCH:
                    stage = 0
                if control and stage >= 20 and control.failures is not None:
                    control.failure(f"stall {stage}",frame,idle_seconds=round(elapsed,2),
                                    recovery_target=stage,opened_hint=opened_level_hint,
                                    expected_next=expected_next,queue_level=numbered.level,queue_restoring=numbered.restoring,
                                    retry_candidates=sorted(w for w in control.record.answers
                                        if w not in control.record.confirmed
                                        and control.record.attempts.get(w)==1
                                        and control.record.previews.get(w)!="match") if control.record else [],
                                    queue_misses=numbered.misses,queue_deferred=numbered.deferred,
                                    previous_word=numbered.previous_word,
                                    bank_fallback=bank_first_state.fallback_reason,
                                    word_drop_active=drop_session.active,word_drop_left=drop_session.count,
                                    crossword=red_state.diagnostics())
                if stage >= 90:
                    stall_snapshot = red_state.diagnostics()
                if stage:
                    print(f"Recovery: {elapsed:.0f}s without progress, stage {stage}.", flush=True)
                    red_state.last_signature = None
                    red_state.rechecked = False
                    # A timeout is not evidence of a new puzzle. Keep a catalog-
                    # verified lattice only when a fresh frame still supports it.
                    retain_red = False
                    if stage >= 10 and red_state.catalog_shape_verified() and (
                            red_state.reference is not None and expected_next is None
                            and not transition_confirmed and not drop_session.active):
                        # No input here. Use the last observation and recheck
                        # again on a fresh capture before the next gesture.
                        if frame is not None:
                            retain_red = red_state.retain_verified(
                                frame, pil_to_bgr(frame), _same_play_surface)
                        if retain_red:
                            print("Recovery: retaining verified catalog geometry and word history.", flush=True)
                    if control and stage>=10:
                        numbered = NumberedQueue.recover(control,numbered)
                    if stage >= 10:
                        wheel_cache = WheelReadCache()
                        if not retain_red and red_state.layout and any(not t.filled for t in red_state.layout.tiles.values()):
                            red_state.reference = None
                        red_state.letter_cache.clear()
                        if bank_first_state.entry is not None:
                            bank_first_state.reference = None
                        if wheel_recovery_state.record:
                            wheel_recovery_state.reset()
                    if stage >= 20:
                        red_state.input_recovery = 1
                    if stage >= 30 and not retain_red:
                        red_state.layout = None
                        red_state.level_checked = False
                    if stage >= 45:
                        if not retain_red:
                            red_state.reset()
                        bank_first_state.reset()
                        wheel_recovery_state.reset()
                        geometry_history.reset()
                        red_missing_scans = 0
                        active_signature = active_answer_bank = None
                        active_completed_words.clear()
                        verified_words.clear()
                        attempted_words.clear()
                    if stage >= 60:
                        quick_until = home_wait_until = 0
                        if not transition_confirmed:
                            expected_next = transition_since = None
                    if stage >= 90:
                        # Never trust an old level hint on a new surface.
                        # The queue retains the identity independently.
                        opened_level_hint = (control.level if control and frame is not None
                            and control.same_board(pil_to_bgr(frame),_same_play_surface) else None)
                        recovery_streak = 0
                        first_scan = True
                if stage >= 90:
                    # A puzzle gets a second pass. Unknown screens never
                    # justify restarting navigation or clearing popup guards.
                    if control:
                        print("Recovery: retaining word evidence across refresh.",flush=True)
                    elif stage >= 180 or not session.records:
                        running = rescan_next = args._perpetual_active = False
                        print("Recovery standby. F12 retries.",flush=True)
                    else:
                        print("Automatic recovery: reacquiring board with word history.",flush=True)
                    try:
                        DIAGNOSTICS.mkdir(parents=True,exist_ok=True)
                        if frame is not None:
                            frame.save(DIAGNOSTICS/"recovery_stall.png")
                        (DIAGNOSTICS/"recovery_stall.json").write_text(json.dumps({
                            "seconds_without_progress":round(now-last_activity_at,2),
                            "words": {str(key):rec.snapshot() for key,rec in session.records.items()},
                            "opened_level":opened_level_hint,
                            "expected_next":expected_next,
                            "red":stall_snapshot,
                            "recovery_streak":recovery_streak,
                        },indent=2),encoding="utf-8")
                    except OSError:
                        pass
                if control and stage and control.escalate(stage):
                    # Recognition latency is not a transport failure. The
                    # reader and HID already raise on failed operations.
                    if stage == 180:
                        control.enter(Phase.WATCH)
                    if (stage == 120 and getattr(args,"startup",None)
                            and frame is not None and not stop.is_set()
                            and numbered_game(frame,args.tesseract_cmd,control)):
                        control.launch = True
                        raise NativeConnectionLost("Verified stalled game, refreshing before relaunch")
                    print("Watchdog: retaining stream, checking fresh screen evidence.",flush=True)

            if running and not stop.is_set():
                rescan_next = True
                recovery_streak = 0 if made_progress or expected_next is not None or time.monotonic() < home_wait_until else recovery_streak + 1
                if not made_progress and not queue_active:
                    navigating = expected_next is not None or time.monotonic() < home_wait_until
                    delay = .12 if navigating or drop_candidate_sent or red_candidate_sent else recovery_delay(recovery_streak)
                    if not navigating:
                        print(f"Recovery: fresh scan in {delay:g}s (F12 pauses; Esc exits).", flush=True)
                    try:
                        wait_for_recovery(delay, lambda: hotkeys.guard(stop))
                    except PauseRequested:
                        if control:
                            control.pauses += 1
                            control.enter(Phase.PAUSED)
                        rescan_next = args._perpetual_active = False
                        print("Paused. Press F12 to resume or Esc to exit.", flush=True)
                    except StopRequested:
                        rescan_next = False
                        if not stop.is_set() or hotkeys.stopped():
                            args._perpetual_active = False
                        # End the outer loop without returning from finally,
                        # which could suppress exceptions and warns on Python 3.14.
                        stop.set()





