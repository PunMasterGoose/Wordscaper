from __future__ import annotations

import time
from collections import Counter
from itertools import combinations
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from wordscaper.models import Cell, GridLayout, Tile, build_slots
from wordscaper.vision.grid import detect_grid, _is_green_filled_tile
from wordscaper.vision.level import detect_level
from wordscaper.vision.wheel import detect_wheel_letters,valid_wheel_ring,NoPlayableWheel
from wordscaper.vision.filled import read_filled_tile_letters
from wordscaper.vision.annotate import save_debug_image
from wordscaper.solver.csp import SolveResult, solve_crossword, solve_with_ocr_recovery
from wordscaper.solver.lexicon import Lexicon
from wordscaper.solver.answer_bank import completed_slot_words, load_answer_bank, match_answer_bank, near_catalog_entry, entries_for_wheel, entries_for_level


def _restore_left_column(layout, expected):
    """Reindex a cropped board using its measured horizontal tile spacing."""
    missing = {c for c in expected if c.col == 0}
    tiles = {}
    pitches = []
    for cell, tile in layout.tiles.items():
        shifted = Cell(cell.row, cell.col + 1)
        tiles[shifted] = replace(tile, cell=shifted)
        right = layout.tiles.get(Cell(cell.row, cell.col + 1))
        if right:
            pitches.append(right.center[0] - tile.center[0])
    if not missing or len(pitches) < 2 or not expected - missing <= tiles.keys():
        return None
    pitch = float(np.median(pitches))
    width = round(float(np.median([t.width for t in tiles.values()])))
    height = round(float(np.median([t.height for t in tiles.values()])))
    if not 0.85 * width <= pitch <= 1.5 * width:
        return None
    x = round(float(np.median([t.center[0] - c.col * pitch for c, t in tiles.items()])))
    if x < width * 0.35:
        return None
    for cell in missing:
        ys = [t.center[1] for c, t in tiles.items() if c.row == cell.row]
        if not ys:
            return None
        y = round(float(np.median(ys)))
        tiles[cell] = Tile(cell, max(0, x - width // 2), y - height // 2,
                           width, height, filled=True)
    return replace(layout, cols=layout.cols + 1, tiles=tiles, slots=build_slots(tiles))


def _green_face(image, tile):
    """Measure saturated tile green around a potentially oversized white glyph."""
    if not isinstance(image, np.ndarray):
        return 0.0
    x, y = tile.center
    radius = round(.45 * min(tile.width, tile.height))
    patch = image[max(0, y-radius):y+radius, max(0, x-radius):x+radius]
    if not patch.size:
        return 0.0
    b, g, r = patch.astype(np.int16).transpose(2, 0, 1)
    return float(np.mean((g > 140) & (g-r > 80) & (g-b > 80)))


def _recover_animated_crossings(image, layout, solution):
    # An enlarged final glyph may hide most of the green face for a frame.
    # Require both intersecting words to be otherwise visibly complete.
    for cell, tile in layout.tiles.items():
        if tile.filled:
            continue
        slots = [s for s in layout.slots if cell in s.cells]
        if len(slots) != 2 or not all(
            layout.tiles[c].filled for s in slots for c in s.cells if c != cell
        ):
            continue
        if _green_face(image, tile) >= .20:
            slot = slots[0]
            letter = solution[slot.slot_id][slot.cells.index(cell)]
            layout.tiles[cell] = replace(tile, filled=True, letter=letter)


def _recover_extra_tile(layout, letters, level, bank_path, active, max_solutions,
                        *, image=None, verified=()):
    """Repair an exact known board after ordinary solving fails."""
    repairs = []
    for puzzle in entries_for_wheel(load_answer_bank(bank_path), letters):
        # Level OCR can read 18 as 10. Require independent completed words
        # and a measured missing column before overriding a bad number.
        anchored = len(completed_slot_words(layout) & set(puzzle["answers"])) >= 2
        trusted = level == puzzle.get("level") or (
            level is None and active and active.get("id") == puzzle.get("id")
        )
        if not trusted and not anchored:
            continue
        expected = {Cell(*rc) for rc in puzzle.get("occupied_cells", [])}
        if not expected:
            continue
        aligned = layout
        restored = set()
        if not expected <= layout.tiles.keys():
            if image is None:
                continue
            aligned = _restore_left_column(layout, expected)
            if aligned is None:
                continue
            restored = {c for c in expected if c.col == 0}
        if not trusted and not restored:
            continue
        extras = aligned.tiles.keys() - expected
        if len(extras) > 1 or not (extras or restored):
            continue
        extra = next(iter(extras), None)
        if extra is not None:
            tile = aligned.tiles[extra]
            if tile.filled or tile.letter or not any(
                s.length == 2 and extra in s.cells for s in aligned.slots
            ):
                continue
        trial = replace(aligned, tiles={c: t for c, t in aligned.tiles.items() if c != extra},
                        slots=build_slots(expected))
        result, corrections = solve_with_ocr_recovery(
            trial, letters, Lexicon(puzzle["answers"]), max_solutions=max_solutions
        )
        if not result.solutions or result.truncated:
            continue
        if restored:
            # Never count a missing column as completed on shape alone.
            if len(result.solutions) != 1:
                continue
            solution = result.solutions[0]
            proven = set()
            for slot in trial.slots:
                word = solution[slot.slot_id]
                if active and active.get("id") == puzzle.get("id") and word in verified:
                    proven.update(slot.cells)
                for cell, letter in zip(slot.cells, word):
                    if cell in restored:
                        trial.tiles[cell] = replace(trial.tiles[cell], letter=letter)
            if any(
                c not in proven and _green_face(image, trial.tiles[c]) < .60
                and not _is_green_filled_tile(
                    image, *trial.tiles[c].center, min(trial.tiles[c].width, trial.tiles[c].height)
                ) for c in restored
            ):
                continue
        match = match_answer_bank(trial, letters, bank_path)
        if match and match["id"] == puzzle.get("id"):
            repairs.append((trial, match, result, corrections, extra))
    return repairs[0] if len(repairs) == 1 else None


def _align_green_tiles(image, layout, template, solution):
    """Check each missing position against the current frame before restoring it."""
    anchors = [t for t in layout.tiles.values() if t.filled and t.letter]
    if len(anchors) < 5:
        # Late scans can contain only the pale half of the crossword.
        # Fit its lattice, then check each omitted cell against the image.
        if len(layout.tiles) < 6 or len(template.tiles) - len(layout.tiles) < 3:
            return None
        anchors = list(layout.tiles.values())
    expected = {c: ch for slot in template.slots
                for c, ch in zip(slot.cells, solution[slot.slot_id])}
    # Measure pitch from green centers, ignoring pale background highlights.
    def axis(index, coords):
        slopes = [(b.center[index] - a.center[index]) / (coords(b) - coords(a))
                  for a in anchors for b in anchors if coords(b) > coords(a)]
        return float(np.median(slopes)) if slopes else 0

    dx = axis(0, lambda t: t.cell.col)
    dy = axis(1, lambda t: t.cell.row)
    size = round(np.median([min(t.width, t.height) for t in anchors]))
    if not size or not .85*size <= min(dx, dy) <= max(dx, dy) <= 1.4*size:
        return None
    x0 = np.median([t.center[0] - t.cell.col*dx for t in anchors])
    y0 = np.median([t.center[1] - t.cell.row*dy for t in anchors])
    matches = []
    for origin in expected:
        dr = origin.row - anchors[0].cell.row
        dc = origin.col - anchors[0].cell.col
        shifted = {Cell(c.row+dr, c.col+dc): t for c, t in layout.tiles.items()}
        extras = shifted.keys() - expected.keys()
        if len(extras) > 1 or any(shifted[c].filled or shifted[c].letter for c in extras):
            continue
        if any(t.letter and expected.get(c) != t.letter for c, t in shifted.items()):
            continue
        tiles = {}
        recovered_blank = False
        for c, letter in expected.items():
            x = round(x0 + (c.col-dc)*dx)
            y = round(y0 + (c.row-dr)*dy)
            if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
                break
            observed = shifted.get(c)
            if observed is None or observed.filled:
                tile = Tile(c, x-size//2, y-size//2, size, size, filled=True, letter=letter)
                if _green_face(image, tile) < .55:
                    # A cropped run can also lose one blank beside its green
                    # crossing. Require a bright, low-contrast tile interior.
                    if observed or recovered_blank or len(expected) - len(shifted) < 4:
                        break
                    r = max(1, round(size * .30))
                    face = image[y-r:y+r, x-r:x+r]
                    if (face.shape[:2] != (2*r, 2*r) or face.mean() < 165
                            or face.mean(axis=(0, 1)).min() < 135
                            or face.std(axis=(0, 1)).max() > 22):
                        break
                    tile = replace(tile, filled=False, letter=None)
                    recovered_blank = True
            else:
                tile = replace(observed, cell=c)
                if _green_face(image, tile) > .15:
                    break
            tiles[c] = tile
        else:
            matches.append(replace(template, tiles=tiles))
    return matches[0] if len(matches) == 1 else None


def _project_known_slots(layout, letters, level, path, active, limit, *, image=None):
    """Align a cropped scan to whole slots of a uniquely solved known puzzle.

    Green crossings remain constraints even after their words were swiped.
    Keep only real screen tiles and local slot IDs for swipe verification.
    """
    if not layout.slots:
        return None
    has_crossings = sum(
        all(layout.tiles[c].filled for c in slot.cells) for slot in layout.slots
    ) >= 2
    matches = []
    for puzzle in entries_for_wheel(load_answer_bank(path), letters):
        same_active = active and active.get("id") == puzzle.get("id")
        cells = {Cell(*rc) for rc in puzzle.get("occupied_cells", [])}
        if len(cells) <= len(layout.tiles):
            continue
        slots = build_slots(cells)
        if len(slots) != len(puzzle["answers"]):
            continue
        template = GridLayout(
            max(c.row for c in cells) + 1, max(c.col for c in cells) + 1,
            {c: Tile(c, 0, 0, 1, 1) for c in cells}, slots,
        )
        result = solve_crossword(template, letters, Lexicon(puzzle["answers"]),
                                 max_solutions=limit)
        if result.truncated or len(result.solutions) != 1:
            continue
        if image is not None:
            rebuilt = _align_green_tiles(image, layout, template, result.solutions[0])
            if rebuilt is not None:
                match = match_answer_bank(rebuilt, letters, path)
                if match and match["id"] == puzzle.get("id"):
                    return match, result, [], rebuilt
        if not has_crossings or (level is not None and level != puzzle.get("level")):
            continue
        words = {slot.cells: result.solutions[0][slot.slot_id] for slot in slots}
        anchor = min(layout.tiles)
        for origin in cells:
            dr, dc = origin.row - anchor.row, origin.col - anchor.col
            mapping = {c: Cell(c.row + dr, c.col + dc) for c in layout.tiles}
            if not cells.issuperset(mapping.values()):
                continue
            visible = {
                slot.slot_id: words.get(tuple(mapping[c] for c in slot.cells))
                for slot in layout.slots
            }
            if not all(visible.values()):
                continue
            expected = {c: ch for slot in layout.slots
                        for c, ch in zip(slot.cells, visible[slot.slot_id])}
            if expected.keys() != layout.tiles.keys():
                continue
            if any(t.letter in letters and t.letter != expected[c]
                   for c, t in layout.tiles.items() if t.letter):
                continue
            anchors = sum(t.filled and t.letter == expected[c] for c, t in layout.tiles.items())
            if anchors < (3 if same_active or level is not None else 4):
                continue
            matches.append((puzzle, visible, expected))
    if len(matches) != 1:
        return None
    puzzle, visible, expected = matches[0]
    corrections = []
    for c, tile in layout.tiles.items():
        if tile.letter and tile.letter != expected[c]:
            corrections.append(dict(row=c.row, col=c.col, before=tile.letter, after=expected[c]))
            layout.tiles[c] = replace(tile, letter=expected[c])
    # Keep the full bank available if the next scan recovers additional slots.
    bank = dict(puzzle, remaining_answers=list(puzzle["answers"]))
    result = SolveResult({key: [word] for key, word in visible.items()}, [visible], [])
    return bank, result, corrections, layout


def _merge_wheel_fragments(wheel, wrong, right):
    """Find one missing wheel position from the other regularly spaced glyphs."""
    pieces = [g for g in wheel if g.letter in wrong]
    keep = [g for g in wheel if g.letter not in wrong]
    if len(pieces) != 2 or len(keep) < 4:
        return None
    points = np.array([g.center for g in keep], dtype=float)
    origin = points.mean(axis=0)
    offsets = points - origin
    matrix = np.column_stack((2*offsets, np.ones(len(keep))))
    fit, _, rank, _ = np.linalg.lstsq(matrix, (offsets**2).sum(axis=1), rcond=None)
    if rank != 3:
        return None
    center = origin + fit[:2]
    radii = np.linalg.norm(points-center, axis=1)
    radius = float(np.mean(radii))
    if radius < 10 or np.max(abs(radii-radius)) > .12*radius:
        return None
    angles = np.sort(np.arctan2(*(points-center).T[::-1]))
    gaps = np.diff(np.r_[angles, angles[0]+2*np.pi])
    step = 2*np.pi/(len(keep)+1)
    gap = int(np.argmax(gaps))
    expected = np.full_like(gaps, step)
    expected[gap] *= 2
    if np.max(abs(gaps-expected)) > .18*step:
        return None
    angle = angles[gap] + gaps[gap]/2
    target = center + radius*np.array([np.cos(angle), np.sin(angle)])
    closest = min(pieces, key=lambda g: np.linalg.norm(g.center-target))
    if np.linalg.norm(closest.center-target) > .40*radius:
        return None
    # Keep the measured position for a whole glyph, or center a split W.
    if all(np.linalg.norm(g.center-target) < .40*radius for g in pieces):
        x, y = np.rint(target).astype(int)
        closest = replace(closest, x=int(x)-closest.width//2, y=int(y)-closest.height//2)
    return keep + [replace(closest, letter=right, confidence=None)]


def _square_outline_supported(image, tile):
    """Look for sustained contrast along three straight tile boundaries."""
    x, y = tile.center
    size = min(tile.width, tile.height)
    inner, outer, span = (round(size * k) for k in (.40, .54, .25))
    if not isinstance(image, np.ndarray) or size < 12:
        return True
    if (x-outer < 0 or y-outer < 0 or x+outer >= image.shape[1]
            or y+outer >= image.shape[0]):
        return True
    patch = image.astype(np.int16) if image.dtype != np.int16 else image
    pairs = []
    for sign in (-1, 1):
        pairs.append((patch[y-span:y+span+1, x+sign*inner],
                      patch[y-span:y+span+1, x+sign*outer]))
        pairs.append((patch[y+sign*inner, x-span:x+span+1],
                      patch[y+sign*outer, x-span:x+span+1]))
    return sum(np.mean(np.max(np.abs(a-b), axis=1) >= 24) >= .70
               for a, b in pairs) >= 3


def _repair_catalog_scan(layout, wheel, level, path, limit, *, image=None):
    """Require a unique repaired geometry and an exhaustive catalog answer set."""
    letters = "".join(sorted(g.letter for g in wheel))
    observed = Counter(letters)
    spurs = []
    for c, tile in layout.tiles.items():
        owners = [s for s in layout.slots if c in s.cells]
        # Foliage can even be classified as green. Never discard a read
        # letter, or a green tile with a visible square boundary.
        possible_false_green = (tile.filled and image is not None
                                and not _square_outline_supported(image, tile))
        if (not tile.letter and (not tile.filled or possible_false_green)
                and len(owners) == 1
                and c in (owners[0].cells[0], owners[0].cells[-1])):
            spurs.append(c)
    repairs = []
    entries = load_answer_bank(path)
    # A wrong wheel can only be corrected when the observed level agrees.
    candidates = list(entries_for_wheel(entries, letters))
    if level is not None:
        candidates.extend(e for e in entries_for_level(entries, level) if e.get("wheel") != letters)
    for entry in candidates:
        if not entry.get("catalog") or entry.get("tile_count") is None:
            continue
        surplus = layout.occupied_count - entry["tile_count"]
        if surplus not in (0, 1, 2) or surplus > len(spurs):
            continue
        # Multiple deletions require the on-screen level as a second anchor.
        if surplus > 1 and level != entry["level"]:
            continue
        expected = entry["wheel"]
        change = None
        corrected = wheel
        if expected != letters:
            if level != entry["level"]:
                continue
            target = Counter(expected)
            wrong = "".join((observed-target).elements())
            right = "".join((target-observed).elements())
            if (wrong, right) in (("V", "W"), ("W", "V")) and observed[wrong] == 1:
                corrected = [replace(g, letter=right, confidence=None)
                             if g.letter == wrong else g for g in wheel]
            elif len(wrong) == 2 and right == "W" and "V" in wrong:
                corrected = _merge_wheel_fragments(wheel, wrong, right)
                if corrected is None:
                    continue
            else:
                continue
            change = (wrong, right)
        elif not surplus:
            continue
        for extras in combinations(spurs, surplus):
            if level != entry["level"] and any(
                layout.tiles[c].filled or not any(
                    s.length == 2 and c in s.cells for s in layout.slots
                ) for c in extras
            ):
                continue
            tiles = {c: t for c, t in layout.tiles.items() if c not in extras}
            slots = build_slots(tiles)
            if ({c for s in slots for c in s.cells} != set(tiles)
                    or sorted(s.length for s in slots) != entry["slot_lengths"]):
                continue
            trial = GridLayout(max(c.row for c in tiles)+1, max(c.col for c in tiles)+1,
                               tiles, slots)
            solved = solve_crossword(trial, expected, Lexicon(entry["answers"]), max_solutions=limit)
            # The catalog can prove the full word set without proving which
            # of two equal-length slots contains each word. Keep every
            # exhaustive assignment for the runner's slot verification.
            if (solved.truncated or not solved.solutions
                    or any(Counter(fill.values()) != Counter(entry["answers"])
                           for fill in solved.solutions)):
                continue
            match = match_answer_bank(trial, expected, path)
            if not match or match["id"] != entry["id"]:
                continue
            extra = extras[0] if len(extras) == 1 else (extras or None)
            repairs.append((trial, corrected, match, solved, extra, change))
    return repairs[0] if len(repairs) == 1 else None


def _catalog_wheel_mismatch(layout, letters, level, path):
    """Find a uniquely anchored near-catalog wheel with one substituted glyph."""
    if level is None:
        return None
    observed = Counter(letters)
    candidates = []
    for entry in entries_for_level(load_answer_bank(path), level):
        if (not entry.get("catalog") or entry.get("tile_count") is None
                or abs(layout.occupied_count - entry["tile_count"]) > 2
                or abs(len(layout.slots) - len(entry["answers"])) > 1):
            continue
        target = Counter(entry["wheel"])
        wrong = "".join((observed-target).elements())
        right = "".join((target-observed).elements())
        if len(wrong) == len(right) == 1:
            candidates.append((entry, wrong, right))
    return candidates[0] if len(candidates) == 1 else None


def _repair_catalog_wheel(layout, wheel, hint, path, limit):
    """Relabel a unique glyph only after the entire catalog crossword fits."""
    if hint is None:
        return None
    entry, wrong, right = hint
    # A repeated misread cannot identify which physical letter to relabel.
    if sum(g.letter == wrong for g in wheel) != 1:
        return None
    if (layout.occupied_count != entry["tile_count"]
            or sorted(s.length for s in layout.slots) != entry["slot_lengths"]):
        return None
    expected = entry["wheel"]
    result = solve_crossword(layout, expected, Lexicon(entry["answers"]), max_solutions=limit)
    if (result.truncated or not result.solutions
            or any(Counter(fill.values()) != Counter(entry["answers"])
                   for fill in result.solutions)):
        return None
    match = match_answer_bank(layout, expected, path)
    if not match or match["id"] != entry["id"]:
        return None
    corrected = [replace(g, letter=right, confidence=None) if g.letter == wrong else g
                 for g in wheel]
    return corrected, match, (wrong, right)


def _near_catalog_entry(layout, letters, level, path):
    """Use a verified level or an unambiguous wheel plus nearby shape."""
    return near_catalog_entry(load_answer_bank(path), letters, layout, level)


def _repair_missing_catalog_tile(layout, letters, entry, limit, *, image=None):
    """Restore a missed lattice cell only when the catalog and pixels support it."""
    if not entry or entry["tile_count"] != layout.occupied_count + 1:
        return None
    tiles = layout.tiles
    if not tiles:
        return None
    # Estimate pitch using all same-row / same-column pairs. This handles
    # non-contiguous rows and a cropped outer edge without using fixed pixels.
    pairs = list(combinations(tiles.values(), 2))
    px = [(b.center[0]-a.center[0])/(b.cell.col-a.cell.col)
          for a,b in pairs if a.cell.row == b.cell.row and a.cell.col != b.cell.col]
    py = [(b.center[1]-a.center[1])/(b.cell.row-a.cell.row)
          for a,b in pairs if a.cell.col == b.cell.col and a.cell.row != b.cell.row]
    if not px or not py:
        return None
    pitch_x, pitch_y = float(np.median(px)), float(np.median(py))
    tw = round(float(np.median([t.width for t in tiles.values()])))
    th = round(float(np.median([t.height for t in tiles.values()])))
    if not (.8*tw <= pitch_x <= 1.6*tw and .8*th <= pitch_y <= 1.6*th):
        return None
    ox = float(np.median([t.center[0]-c.col*pitch_x for c,t in tiles.items()]))
    oy = float(np.median([t.center[1]-c.row*pitch_y for c,t in tiles.items()]))
    neighbors = {Cell(c.row+dr,c.col+dc) for c in tiles
                 for dr,dc in ((-1,0),(1,0),(0,-1),(0,1))} - set(tiles)
    lex = Lexicon(entry["answers"])
    repairs = []
    for missing in sorted(neighbors):
        x,y = round(ox+missing.col*pitch_x), round(oy+missing.row*pitch_y)
        if image is not None:
            h,w = image.shape[:2]
            if not (tw/2 <= x <= w-tw/2 and .10*h+th/2 <= y <= .60*h-th/2):
                continue
        tile = Tile(missing, x-tw//2, y-th//2, tw, th)
        # Normalize any newly recovered negative row/column.
        cells = set(tiles) | {missing}
        r0,c0 = min(0,min(c.row for c in cells)), min(0,min(c.col for c in cells))
        corrected = {}
        for c,t in {**tiles, missing:tile}.items():
            key = Cell(c.row-r0,c.col-c0)
            corrected[key] = replace(t, cell=key)
        slots = build_slots(corrected)
        if (sorted(s.length for s in slots) != entry["slot_lengths"]
                or {c for s in slots for c in s.cells} != set(corrected)):
            continue
        trial = GridLayout(max(c.row for c in corrected)+1,
                           max(c.col for c in corrected)+1, corrected, slots)
        result = solve_crossword(trial, letters, lex, max_solutions=limit)
        if (result.truncated or not result.solutions
                or any(Counter(s.values()) != Counter(entry["answers"])
                       for s in result.solutions)):
            continue
        # Require a real tile boundary, including for coin-covered faces.
        if image is not None and not _square_outline_supported(image, tile):
            continue
        key = Cell(missing.row-r0, missing.col-c0)
        repairs.append((trial,result,key))
    return repairs[0] if len(repairs) == 1 else None


def analyze_image(
    screenshot: str | Path | np.ndarray,
    dictionary: str | Path,
    *,
    max_solutions: int = 25,
    tesseract_cmd: str | None = None,
    debug_image: str | Path | None = None,
    lexicon: Lexicon | None = None,
    answer_bank_path: str | Path | None = "data/wordscapes_answers.json",
    answer_bank_override: dict | None = None,
    excluded_answers: set[str] | None = None,
    wheel_cache=None,
    opened_level_hint=None,
    require_complete_wheel=False,
    observation=None,
):
    """Analyze one in-memory BGR frame and return the report and reusable geometry."""
    total_started = time.perf_counter()
    if isinstance(screenshot, (str, Path)):
        image = cv2.imread(str(screenshot))
        if image is None:
            raise FileNotFoundError(f"Could not read screenshot: {screenshot}")
    else:
        image = np.asarray(screenshot)
    if image is None or image.ndim != 3:
        raise ValueError("Expected a color screenshot (H x W x 3).")

    if observation is not None and image is not observation.image:
        raise ValueError("Crossword observation belongs to another capture.")
    def observe(key, read):
        return observation.read(key, read) if observation is not None else read()
    timings: dict[str, float] = {}
    wheel=None
    if require_complete_wheel:
        started = time.perf_counter()
        wheel=observe("wheel.strict", lambda: detect_wheel_letters(
            image,tesseract_cmd=tesseract_cmd,cache=wheel_cache,require_ring=True))
        if not valid_wheel_ring([g.center for g in wheel],image.shape):
            raise NoPlayableWheel("No complete letter wheel on this screen.")
        timings["wheel"] = time.perf_counter()-started

    started = time.perf_counter()
    failure_debug_image = None
    if debug_image is not None:
        failure_debug_image = Path(debug_image).with_name("grid_failure.png")
    layout = observe("grid", lambda: detect_grid(image, failure_debug_image=failure_debug_image))
    if layout.occupied_count < 4 or not any(s.length >= 3 for s in layout.slots):
        raise ValueError("No connected crossword grid detected: implausibly small crossword; refreshing.")
    timings["grid"] = time.perf_counter() - started

    started = time.perf_counter()
    layout = read_filled_tile_letters(
        image, layout, tesseract_cmd=tesseract_cmd
    )
    timings["fixed_letters"] = time.perf_counter() - started

    started = time.perf_counter()
    if wheel is None:
        wheel = observe("wheel", lambda: detect_wheel_letters(image, tesseract_cmd=tesseract_cmd, cache=wheel_cache))
        timings["wheel"] = time.perf_counter() - started
    letters = "".join(sorted(item.letter for item in wheel))
    if not letters:
        raise ValueError("No wheel letters were recognized. Check the screenshot and OCR setup.")
    lexicon = lexicon or Lexicon.from_file(dictionary)

    started = time.perf_counter()
    level = opened_level_hint if opened_level_hint is not None else observe(
        "level", lambda: detect_level(image, tesseract_cmd=tesseract_cmd))
    timings["level"] = time.perf_counter() - started

    answer_bank_match = None
    if answer_bank_override is not None and not answer_bank_override.get("catalog"):
        override_wheel = "".join(sorted(str(answer_bank_override.get("wheel", "")).upper()))
        current_wheel = "".join(sorted(letters.upper()))
        answer_lengths = Counter(
            len(str(word)) for word in answer_bank_override.get("answers", [])
        )
        current_lengths = Counter(slot.length for slot in layout.slots)
        level_compatible = (
            level is None
            or answer_bank_override.get("level") is None
            or level == answer_bank_override.get("level")
        )
        shape_compatible = all(
            count <= answer_lengths[length]
            for length, count in current_lengths.items()
        )
        if (
            override_wheel == current_wheel
            and level_compatible
            and shape_compatible
        ):
            answer_bank_match = dict(answer_bank_override)
    if answer_bank_match is None:
        answer_bank_match = match_answer_bank(layout, letters, answer_bank_path)

    started = time.perf_counter()
    wheel_change = None
    mismatch_hint = None
    if answer_bank_match is None:
        mismatch_hint = _catalog_wheel_mismatch(layout, letters, level, answer_bank_path)
        repaired_wheel = _repair_catalog_wheel(
            layout, wheel, mismatch_hint, answer_bank_path, max_solutions
        )
        if repaired_wheel is not None:
            wheel, answer_bank_match, wheel_change = repaired_wheel
            letters = answer_bank_match["wheel"]
    catalog_hint = _near_catalog_entry(layout, letters, level, answer_bank_path)
    projected = _project_known_slots(
        layout, letters, level, answer_bank_path, answer_bank_override, max_solutions,
        image=image,
    )
    if projected is not None:
        answer_bank_match, result, ocr_corrections, layout = projected
    else:
        if answer_bank_match is not None:
            bank_words = answer_bank_match.get(
                "remaining_answers", answer_bank_match["answers"]
            )
            excluded = {str(word).upper() for word in (excluded_answers or set())}
            # Completed words still constrain slots when the full board is visible.
            # Only a genuinely reduced board can exclude already-entered answers.
            full_board = len(layout.slots) == len(answer_bank_match["answers"])
            solver_words = [
                str(word).upper() for word in bank_words
                if full_board or str(word).upper() not in excluded
            ]
            solver_lexicon = Lexicon(solver_words)
        elif catalog_hint is not None:
            # Even an internally consistent dictionary fill is suspect when a
            # known board is missing tiles. Do not submit non-catalog words.
            solver_lexicon = Lexicon(catalog_hint["answers"])
        else:
            solver_lexicon = lexicon
        result, ocr_corrections = solve_with_ocr_recovery(
            layout, letters, solver_lexicon, max_solutions=max_solutions
        )
    # A completed word can be misread before the initial bank lookup.
    # Recheck the signature after conservative dictionary OCR recovery.
    if answer_bank_match is None and ocr_corrections:
        repaired_match = match_answer_bank(layout, letters, answer_bank_path)
        if repaired_match is not None:
            bank_result, _ = solve_with_ocr_recovery(
                layout, letters, Lexicon(repaired_match["remaining_answers"]),
                max_solutions=max_solutions,
            )
            if bank_result.solutions:
                answer_bank_match = repaired_match
                result = bank_result
    removed_tile = None
    removed_tiles = []
    restored_tile = None
    if answer_bank_match is None and catalog_hint is not None:
        recovered = _repair_missing_catalog_tile(
            layout, letters, catalog_hint, max_solutions, image=image
        )
        if recovered is not None:
            trial, repaired_result, cell = recovered
            match = match_answer_bank(trial, letters, answer_bank_path)
            if match and match["id"] == catalog_hint["id"]:
                layout, result, answer_bank_match = trial, repaired_result, match
                restored_tile = [cell.row,cell.col]
    # A cropped three-letter word can itself form a valid two-letter
    # dictionary word. Prefer a proven full board over that incidental fit.
    if not result.solutions or (
        answer_bank_match is None and (catalog_hint is not None or mismatch_hint is not None or
                                      any(slot.length == 2 for slot in layout.slots))
    ):
        repair = _recover_extra_tile(
            layout, letters, level, answer_bank_path, answer_bank_override, max_solutions,
            image=image, verified=excluded_answers or (),
        )
        if repair is not None:
            layout, answer_bank_match, result, ocr_corrections, extra = repair
            removed_tile = [extra.row, extra.col] if extra is not None else None
            removed_tiles = [removed_tile] if removed_tile is not None else []
        elif answer_bank_match is None:
            recovered = _repair_catalog_scan(
                layout, wheel, level, answer_bank_path, max_solutions, image=image
            )
            if recovered is not None:
                layout, wheel, answer_bank_match, result, extra, wheel_change = recovered
                letters = answer_bank_match["wheel"]
                extras = extra if isinstance(extra, tuple) else (() if extra is None else (extra,))
                removed_tiles = [[c.row, c.col] for c in extras]
                removed_tile = removed_tiles[0] if len(removed_tiles) == 1 else None
    if mismatch_hint is not None and answer_bank_match is None:
        entry, wrong, right = mismatch_hint
        result = SolveResult({}, [], [
            f"Level {level} wheel OCR conflict ({wrong} vs {right}); "
            "catalog geometry is not yet verified. Refreshing instead of guessing."
        ])
    elif catalog_hint is not None and answer_bank_match is None:
        result = SolveResult({}, [], [
            f"Level {catalog_hint['level']} catalog agrees with wheel {letters}, but geometry is not yet verified; "
            f"expected {catalog_hint['tile_count']} tiles, detected {layout.occupied_count}. "
            "Refreshing instead of using unrelated dictionary words."
        ])
    if answer_bank_match and len(result.solutions) == 1 and not result.truncated:
        _recover_animated_crossings(image, layout, result.solutions[0])
    timings["solver"] = time.perf_counter() - started

    debug_path = None
    if debug_image is not None:
        started = time.perf_counter()
        debug_path = str(save_debug_image(image, debug_image, layout, wheel))
        timings["debug_image"] = time.perf_counter() - started

    timings["total"] = time.perf_counter() - total_started
    report = {
        "level": level,
        "letters": letters,
        "filled_cells": {
            f"{cell.row},{cell.col}": tile.letter
            for cell, tile in layout.tiles.items()
            if tile.filled
        },
        "wheel": [
            {"letter": item.letter, "center": list(item.center), "confidence": item.confidence}
            for item in wheel
        ],
        "grid": layout.to_dict(),
        "candidates": result.candidates,
        "solutions": result.solutions,
        "answer_bank_match": answer_bank_match,
        "solutions_exhaustive": not result.truncated,
        "contradictions": result.contradictions,
        "removed_extra_tile": removed_tile,
        "removed_extra_tiles": removed_tiles,
        "restored_missing_tile": restored_tile,
        "wheel_correction": wheel_change,
        "ocr_corrections": ocr_corrections,
        "dictionary_words": len(lexicon.words),
        "debug_image": debug_path,
        "timings": {key: round(value, 3) for key, value in timings.items()},
    }
    return report, layout, wheel


def analyze_screenshot(
    screenshot: str | Path,
    dictionary: str | Path,
    *,
    max_solutions: int = 25,
    tesseract_cmd: str | None = None,
    debug_image: str | Path | None = None,
    answer_bank_path: str | Path | None = "data/wordscapes_answers.json",
) -> dict:
    report, _, _ = analyze_image(
        screenshot,
        dictionary,
        max_solutions=max_solutions,
        tesseract_cmd=tesseract_cmd,
        debug_image=debug_image,
        answer_bank_path=answer_bank_path,
    )
    return report


