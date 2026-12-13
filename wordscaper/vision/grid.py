from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from wordscaper.models import Cell, GridLayout, Tile, build_slots


@dataclass(frozen=True)
class GridDetectionConfig:
    # Wordscapes boards sit in the upper-middle of the screen. Include the
    # left screen edge because the leftmost crossword column can touch it.
    x_min: float = 0.0
    x_max: float = 0.99
    y_min: float = 0.10
    y_max: float = 0.60
    min_tile_width_ratio: float = 0.065
    max_tile_width_ratio: float = 0.25
    min_tile_height_ratio: float = 0.065
    max_tile_height_ratio: float = 0.25
    min_aspect: float = 0.76
    max_aspect: float = 1.24
    min_fill_ratio: float = 0.48
    row_cluster_fraction: float = 0.48
    # Keep the original dark-tile path for alternate themes and synthetic tests.
    threshold_values: tuple[int, ...] = (58, 68, 78, 88, 98, 108, 118, 128, 138, 148, 158, 168, 178)
    # The live Wordscapes board uses pale, translucent tiles over a dark,
    # textured background. Sweep normal (not inverted) brightness thresholds.
    bright_threshold_values: tuple[int, ...] = (150, 160, 170, 175, 180, 185, 190, 195, 200, 210, 220)


def _cluster_centers(values: list[float], tolerance: float) -> list[float]:
    if not values:
        return []
    ordered = sorted(values)
    groups: list[list[float]] = [[ordered[0]]]
    for value in ordered[1:]:
        if value - groups[-1][-1] <= tolerance:
            groups[-1].append(value)
        else:
            groups.append([value])
    return [float(np.median(group)) for group in groups]


def _deduplicate_boxes(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    kept: list[tuple[int, int, int, int]] = []
    for box in boxes:
        x, y, w, h = box
        duplicate = False
        for kx, ky, kw, kh in kept:
            ix0, iy0 = max(x, kx), max(y, ky)
            ix1, iy1 = min(x + w, kx + kw), min(y + h, ky + kh)
            intersection = max(0, ix1 - ix0) * max(0, iy1 - iy0)
            union = w * h + kw * kh - intersection
            if union and intersection / union >= 0.42:
                duplicate = True
                break
        if not duplicate:
            kept.append(box)
    return kept


def _boxes_for_mask(
    mask: np.ndarray,
    cfg: GridDetectionConfig,
    width: int,
    x0: int,
    y0: int,
) -> list[tuple[int, int, int, int]]:
    # Original inverted-threshold detector, retained for dark-tile themes.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        aspect = w / max(h, 1)
        fill = cv2.contourArea(contour) / max(w * h, 1)
        if not (cfg.min_tile_width_ratio * width <= w <= cfg.max_tile_width_ratio * width):
            continue
        if not (cfg.min_tile_height_ratio * width <= h <= cfg.max_tile_height_ratio * width):
            continue
        if not (cfg.min_aspect <= aspect <= cfg.max_aspect):
            continue
        if fill < cfg.min_fill_ratio:
            continue
        boxes.append((x + x0, y + y0, w, h))

    boxes = _deduplicate_boxes(boxes)
    if len(boxes) < 2:
        return boxes

    med_w = float(np.median([b[2] for b in boxes]))
    med_h = float(np.median([b[3] for b in boxes]))
    return [
        b for b in boxes
        if abs(b[2] - med_w) <= max(5, med_w * 0.28)
        and abs(b[3] - med_h) <= max(5, med_h * 0.28)
    ]


def _layout_from_boxes(
    boxes: list[tuple[int, int, int, int]],
    cfg: GridDetectionConfig,
) -> tuple[GridLayout | None, float]:
    if len(boxes) < 2:
        return None, float("-inf")

    centers_x = [x + w / 2 for x, _, w, _ in boxes]
    centers_y = [y + h / 2 for _, y, _, h in boxes]
    median_tile = float(np.median([min(w, h) for _, _, w, h in boxes]))
    x_centers = _cluster_centers(centers_x, median_tile * cfg.row_cluster_fraction)
    y_centers = _cluster_centers(centers_y, median_tile * cfg.row_cluster_fraction)
    if not x_centers or not y_centers:
        return None, float("-inf")

    def infer_pitch(centers: list[float]) -> float:
        if len(centers) <= 1:
            return median_tile * 1.08
        gaps = np.diff(centers)
        plausible = [gap for gap in gaps if median_tile * 0.92 <= gap <= median_tile * 1.70]
        return float(min(plausible)) if plausible else median_tile * 1.08

    x_spacing, y_spacing = infer_pitch(x_centers), infer_pitch(y_centers)
    if x_spacing <= 0 or y_spacing <= 0:
        return None, float("-inf")

    normalized_w = int(round(np.median([b[2] for b in boxes])))
    normalized_h = int(round(np.median([b[3] for b in boxes])))
    tiles: dict[Cell, Tile] = {}
    residuals: list[float] = []
    for x, y, w, h in boxes:
        cx, cy = x + w / 2, y + h / 2
        col = int(round((cx - x_centers[0]) / x_spacing))
        row = int(round((cy - y_centers[0]) / y_spacing))
        expected_x = x_centers[0] + col * x_spacing
        expected_y = y_centers[0] + row * y_spacing
        dx, dy = abs(cx - expected_x), abs(cy - expected_y)
        if dx > x_spacing * 0.28 or dy > y_spacing * 0.28:
            continue
        cell = Cell(row, col)
        if cell not in tiles:
            tiles[cell] = Tile(
                cell,
                int(round(expected_x - normalized_w / 2)),
                int(round(expected_y - normalized_h / 2)),
                normalized_w,
                normalized_h,
            )
            residuals.append(dx / x_spacing + dy / y_spacing)

    if len(tiles) < 2:
        return None, float("-inf")

    slots = build_slots(tiles)
    participating = {cell for slot in slots for cell in slot.cells}
    tiles = {cell: tile for cell, tile in tiles.items() if cell in participating}
    slots = build_slots(tiles)
    if len(tiles) < 2 or not slots:
        return None, float("-inf")

    rows = max(cell.row for cell in tiles) + 1
    cols = max(cell.col for cell in tiles) + 1
    layout = GridLayout(rows, cols, tiles, slots)
    residual = float(np.mean(residuals)) if residuals else 1.0
    score = len(tiles) * 100 + len(slots) * 5 - residual * 10
    return layout, score


def _find_bright_tile_boxes(
    image: np.ndarray,
    cfg: GridDetectionConfig,
    threshold: int,
) -> list[tuple[int, int, int, int]]:
    """Find pale square tile candidates using a normal brightness threshold."""
    height, width = image.shape[:2]
    x0, x1 = int(width * cfg.x_min), int(width * cfg.x_max)
    y0, y1 = int(height * cfg.y_min), int(height * cfg.y_max)
    roi = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)[1]
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        aspect = w / max(h, 1)
        fill = cv2.contourArea(contour) / max(w * h, 1)
        if not (cfg.min_tile_width_ratio * width <= w <= cfg.max_tile_width_ratio * width):
            continue
        if not (cfg.min_tile_height_ratio * width <= h <= cfg.max_tile_height_ratio * width):
            continue
        if not (cfg.min_aspect <= aspect <= cfg.max_aspect):
            continue
        if fill < 0.62:
            continue
        boxes.append((x + x0, y + y0, w, h))

    boxes = _deduplicate_boxes(boxes)
    if not boxes:
        return []
    med_w = float(np.median([b[2] for b in boxes]))
    med_h = float(np.median([b[3] for b in boxes]))
    return [
        b for b in boxes
        if abs(b[2] - med_w) <= max(5, med_w * 0.28)
        and abs(b[3] - med_h) <= max(5, med_h * 0.28)
    ]



def _find_green_tile_boxes(
    image: np.ndarray,
    cfg: GridDetectionConfig,
) -> list[tuple[int, int, int, int]]:
    """Find already-filled bright-green Wordscapes tiles.

    Filled cells use a saturated green face with a white glyph. They are
    geometrically part of the crossword even though the pale-empty-tile
    threshold detector cannot see them.
    """
    height, width = image.shape[:2]
    x0, x1 = int(width * cfg.x_min), int(width * cfg.x_max)
    y0, y1 = int(height * cfg.y_min), int(height * cfg.y_max)
    roi = image[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(
        hsv,
        np.array((42, 135, 100), dtype=np.uint8),
        np.array((82, 255, 255), dtype=np.uint8),
    )
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
        iterations=1,
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        aspect = w / max(h, 1)
        fill = cv2.contourArea(contour) / max(w * h, 1)
        if not (cfg.min_tile_width_ratio * width <= w <= cfg.max_tile_width_ratio * width):
            continue
        if not (cfg.min_tile_height_ratio * width <= h <= cfg.max_tile_height_ratio * width):
            continue
        if not (0.78 <= aspect <= 1.22) or fill < 0.62:
            continue
        boxes.append((x + x0, y + y0, w, h))
    return _deduplicate_boxes(boxes)

def _bright_grid_geometry(
    boxes: list[tuple[int, int, int, int]],
    cfg: GridDetectionConfig,
) -> dict | None:
    """Infer the crossword lattice from the reliable bright tile candidates."""
    # Late-game boards can leave only three pale cells visible while the
    # rest of the crossword is already green. Three non-collinear anchors
    # are enough to infer the lattice when one axis has a two-cell gap.
    if len(boxes) < 3:
        return None
    centers_x = [x + w / 2 for x, _, w, _ in boxes]
    centers_y = [y + h / 2 for _, y, _, h in boxes]
    tile_size = float(np.median([min(w, h) for _, _, w, h in boxes]))
    x_centers = _cluster_centers(centers_x, tile_size * cfg.row_cluster_fraction)
    y_centers = _cluster_centers(centers_y, tile_size * cfg.row_cluster_fraction)
    if len(x_centers) < 2 or len(y_centers) < 2:
        return None

    def infer_pitch(centers: list[float]) -> float:
        gaps = np.diff(centers)
        expected = tile_size * 1.08
        plausible = []
        for gap in gaps:
            # Sparse seed cells may be separated by one or more missing
            # columns/rows. Normalize each gap by its nearest lattice multiple.
            multiple = max(1, int(round(float(gap) / expected)))
            pitch = float(gap) / multiple
            if tile_size * 0.82 <= pitch <= tile_size * 1.30:
                plausible.append(pitch)
        # Median spacing prevents a single distorted gap from accumulating drift.
        return float(np.median(plausible)) if plausible else expected

    pitch_x, pitch_y = infer_pitch(x_centers), infer_pitch(y_centers)
    if pitch_x <= 0 or pitch_y <= 0:
        return None

    seed_cells: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    for box in boxes:
        x, y, w, h = box
        cx, cy = x + w / 2, y + h / 2
        col = int(round((cx - x_centers[0]) / pitch_x))
        row = int(round((cy - y_centers[0]) / pitch_y))
        expected_x = x_centers[0] + col * pitch_x
        expected_y = y_centers[0] + row * pitch_y
        if abs(cx - expected_x) > pitch_x * 0.30 or abs(cy - expected_y) > pitch_y * 0.30:
            continue
        seed_cells.setdefault((row, col), box)

    if len(seed_cells) < 3:
        return None
    return {
        "origin_x": x_centers[0],
        "origin_y": y_centers[0],
        "pitch_x": pitch_x,
        "pitch_y": pitch_y,
        "tile_size": tile_size,
        "tile_width": int(round(np.median([b[2] for b in boxes]))),
        "tile_height": int(round(np.median([b[3] for b in boxes]))),
        "seed_cells": seed_cells,
        "rows": max(row for row, _ in seed_cells) + 1,
        "cols": max(col for _, col in seed_cells) + 1,
    }


def _tile_edge_metrics(
    gray: np.ndarray,
    saturation: np.ndarray,
    x: int,
    y: int,
    tile_size: float,
) -> dict | None:
    """Measure the bright tile face against the narrow gutter outside its edge."""
    height, width = gray.shape
    span = max(8, int(round(tile_size * 0.24)))
    inner_start = max(2, int(round(tile_size * 0.40)))
    inner_end = max(inner_start + 1, int(round(tile_size * 0.47)))
    outer_start = max(inner_end + 1, int(round(tile_size * 0.52)))
    outer_end = max(outer_start + 1, int(round(tile_size * 0.56)))
    patch_radius = max(8, int(round(tile_size * 0.30)))
    if (
        x - outer_end < 0 or x + outer_end >= width
        or y - outer_end < 0 or y + outer_end >= height
        or x - patch_radius < 0 or x + patch_radius >= width
        or y - patch_radius < 0 or y + patch_radius >= height
    ):
        return None

    side_inside: dict[str, list[np.ndarray]] = {
        "left": [], "right": [], "top": [], "bottom": []
    }
    side_outside: dict[str, list[np.ndarray]] = {
        "left": [], "right": [], "top": [], "bottom": []
    }
    for offset in range(inner_start, inner_end + 1):
        side_inside["left"].append(gray[y - span:y + span + 1, x - offset])
        side_inside["right"].append(gray[y - span:y + span + 1, x + offset])
        side_inside["top"].append(gray[y - offset, x - span:x + span + 1])
        side_inside["bottom"].append(gray[y + offset, x - span:x + span + 1])
    for offset in range(outer_start, outer_end + 1):
        side_outside["left"].append(gray[y - span:y + span + 1, x - offset])
        side_outside["right"].append(gray[y - span:y + span + 1, x + offset])
        side_outside["top"].append(gray[y - offset, x - span:x + span + 1])
        side_outside["bottom"].append(gray[y + offset, x - span:x + span + 1])

    inside_parts = [part for parts in side_inside.values() for part in parts]
    outside_parts = [part for parts in side_outside.values() for part in parts]
    inside = np.concatenate(inside_parts)
    outside = np.concatenate(outside_parts)
    edge_sides = {
        side: float(
            np.mean(np.concatenate(side_inside[side]))
            - np.mean(np.concatenate(side_outside[side]))
        )
        for side in side_inside
    }
    patch = gray[
        y - patch_radius:y + patch_radius + 1,
        x - patch_radius:x + patch_radius + 1,
    ]
    sat_patch = saturation[
        y - patch_radius:y + patch_radius + 1,
        x - patch_radius:x + patch_radius + 1,
    ]
    inside_mean = float(np.mean(inside))
    outside_mean = float(np.mean(outside))
    return {
        "inside": inside_mean,
        "edge": inside_mean - outside_mean,
        "p25": float(np.percentile(patch, 25)),
        "saturation": float(np.median(sat_patch)),
        "edge_sides": edge_sides,
    }


def _refine_bright_tile_center(
    gray: np.ndarray,
    saturation: np.ndarray,
    x: int,
    y: int,
    tile_size: float,
) -> tuple[int, int, dict] | None:
    """Nudge a predicted lattice point onto the strongest square-edge response."""
    radius = max(6, int(round(tile_size * 0.14)))
    span = max(8, int(round(tile_size * .24)))
    inner_start = max(2, int(round(tile_size * .40)))
    inner_end = max(inner_start + 1, int(round(tile_size * .47)))
    outer_start = max(inner_end + 1, int(round(tile_size * .52)))
    outer_end = max(outer_start + 1, int(round(tile_size * .56)))
    margin = max(outer_end, max(8, int(round(tile_size * .30))))
    height, width = gray.shape
    offsets = np.arange(-radius, radius+1, 2)
    xx, yy = np.meshgrid(x+offsets, y+offsets)
    xs, ys = xx.ravel(), yy.ravel()
    valid = ((xs-margin >= 0) & (xs+margin < width)
             & (ys-margin >= 0) & (ys+margin < height))
    xs, ys = xs[valid], ys[valid]
    if not len(xs):
        return None

    # Every candidate uses the same rectangular edge strips. Integral sums
    # evaluate their exact means together instead of thousands of tiny arrays.
    x0, y0 = int(xs.min())-margin, int(ys.min())-margin
    patch = gray[y0:int(ys.max())+margin+1, x0:int(xs.max())+margin+1]
    integral = cv2.integral(patch, sdepth=cv2.CV_64F)
    u, v = xs-x0, ys-y0

    def rect(left, top, right, bottom):
        return (integral[v+bottom+1,u+right+1] - integral[v+top,u+right+1]
                - integral[v+bottom+1,u+left] + integral[v+top,u+left]) / (
                    (right-left+1)*(bottom-top+1))

    def ring(lo, hi):
        return (rect(-hi,-span,-lo,span) + rect(lo,-span,hi,span)
                + rect(-span,-hi,span,-lo) + rect(-span,lo,span,hi)) / 4

    inside = ring(inner_start, inner_end)
    base = 1.03*inside - ring(outer_start, outer_end)
    # The omitted percentile and saturation terms can add at most 2.55.
    # Only candidates that can still win need expensive full metrics.
    order = np.argsort(-base, kind="stable")
    best = None
    for i in order:
        if best is not None and base[i] + 2.55 < best[0] - 1e-9:
            break
        cx, cy = int(xs[i]), int(ys[i])
        metrics = _tile_edge_metrics(gray, saturation, cx, cy, tile_size)
        if metrics is None:
            continue
        score = (metrics["edge"] + .03*metrics["inside"]
                 + .01*metrics["p25"] - .02*metrics["saturation"])
        # Match the original row-major tie break exactly.
        if best is None or score > best[0] or (score == best[0] and i < best[4]):
            best = (score, cx, cy, metrics, i)
    return None if best is None else best[1:4]


def _is_green_filled_tile(
    image: np.ndarray,
    x: int,
    y: int,
    tile_size: float,
) -> bool:
    """Classify a completed green tile from a local patch at its lattice center."""
    height, width = image.shape[:2]
    radius = max(10, int(round(tile_size * 0.34)))
    x0, x1 = max(0, x - radius), min(width, x + radius + 1)
    y0, y1 = max(0, y - radius), min(height, y + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return False
    patch = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(patch)
    green = (
        (hue >= 45) & (hue <= 80)
        & (saturation >= 150) & (value >= 140)
    )
    return (
        float(np.mean(green)) >= 0.60
        and float(np.mean(saturation)) >= 150.0
        and float(np.mean(value)) >= 150.0
    )


def _layout_from_bright_boxes(
    image: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    cfg: GridDetectionConfig,
) -> tuple[GridLayout | None, float]:
    geometry = _bright_grid_geometry(boxes, cfg)
    if geometry is None:
        return None, float("-inf")

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    tile_size = geometry["tile_size"]

    seed_metrics: dict[tuple[int, int], dict] = {}
    for cell, box in geometry["seed_cells"].items():
        x, y, w, h = box
        metrics = _tile_edge_metrics(
            gray, saturation, int(round(x + w / 2)), int(round(y + h / 2)), tile_size
        )
        if metrics is not None:
            seed_metrics[cell] = metrics
    if len(seed_metrics) < 2:
        return None, float("-inf")

    median_edge = float(np.median([m["edge"] for m in seed_metrics.values()]))
    median_inside = float(np.median([m["inside"] for m in seed_metrics.values()]))
    median_p25 = float(np.median([m["p25"] for m in seed_metrics.values()]))
    edge_threshold = max(22.0, median_edge * 0.35)
    inside_threshold = max(100.0, median_inside - 55.0)
    p25_threshold = max(100.0, median_p25 - 55.0)

    # A board can begin with already-completed green words above the first
    # pale row. Extend upward while a full green tile is found on the lattice.
    while True:
        candidate_y = int(round(geometry["origin_y"] - geometry["pitch_y"]))
        green_columns = [
            col for col in range(geometry["cols"])
            if _is_green_filled_tile(
                image,
                int(round(geometry["origin_x"] + col * geometry["pitch_x"])),
                candidate_y,
                tile_size,
            )
        ]
        if not green_columns:
            break
        geometry["origin_y"] = float(candidate_y)
        geometry["rows"] += 1
        geometry["seed_cells"] = {
            (row + 1, col): box
            for (row, col), box in geometry["seed_cells"].items()
        }
        seed_metrics = {
            (row + 1, col): metrics
            for (row, col), metrics in seed_metrics.items()
        }

    # Recover a possible leftmost column when its pale face blends into foliage.
    left_x = int(round(geometry["origin_x"] - geometry["pitch_x"]))
    left_hits = []
    for row in range(geometry["rows"]):
        expected_y = int(round(geometry["origin_y"] + row * geometry["pitch_y"]))
        metrics = _tile_edge_metrics(gray, saturation, left_x, expected_y, tile_size)
        if metrics is not None and (
            metrics["edge"] >= edge_threshold
            and metrics["inside"] >= inside_threshold
            and (
                metrics["p25"] >= p25_threshold
                or metrics["edge"] >= edge_threshold * 1.6
            )
            # A forest highlight can be brighter than its surroundings on
            # one or two sides and mimic a pale tile in the aggregate score.
            # A real translucent square has a visible boundary on at least
            # three sides, including when a butterfly or hint covers its face.
            and sum(
                edge >= max(12.0, edge_threshold * 0.55)
                for edge in metrics["edge_sides"].values()
            ) >= 3
        ):
            left_hits.append(row)
    if left_hits:
        geometry["origin_x"] = float(left_x)
        geometry["cols"] += 1
        geometry["seed_cells"] = {
            (row, col + 1): box
            for (row, col), box in geometry["seed_cells"].items()
        }
        seed_metrics = {
            (row, col + 1): metrics
            for (row, col), metrics in seed_metrics.items()
        }

    # Do not stop at the pale seed-cell bounding box. On a mostly completed
    # board, green cells can extend several rows and columns beyond the last
    # remaining pale cells. Probe the screen ROI on the inferred lattice.
    roi_x0 = int(width * cfg.x_min)
    roi_x1 = int(width * cfg.x_max)
    roi_y0 = int(height * cfg.y_min)
    roi_y1 = int(height * cfg.y_max)
    max_col = int(np.floor(
        (roi_x1 - tile_size * 0.5 - geometry["origin_x"]) / geometry["pitch_x"]
    ))
    max_row = int(np.floor(
        (roi_y1 - tile_size * 0.5 - geometry["origin_y"]) / geometry["pitch_y"]
    ))
    geometry["cols"] = max(geometry["cols"], max_col + 1)
    geometry["rows"] = max(geometry["rows"], max_row + 1)

    def valid_pale_metrics(metrics: dict | None) -> bool:
        return bool(
            metrics is not None
            and metrics["edge"] >= edge_threshold
            and metrics["inside"] >= inside_threshold
            and (
                metrics["p25"] >= p25_threshold
                or metrics["edge"] >= edge_threshold * 1.6
            )
            # A forest highlight can be brighter than its surroundings on
            # one or two sides and mimic a pale tile in the aggregate score.
            # A real translucent square has a visible boundary on at least
            # three sides, even when an icon obscures the tile face.
            and sum(
                edge >= max(12.0, edge_threshold * 0.55)
                for edge in metrics["edge_sides"].values()
            ) >= 3
        )

    tiles: dict[Cell, Tile] = {}
    for row in range(geometry["rows"]):
        for col in range(geometry["cols"]):
            cell_key = (row, col)
            expected_x = int(round(geometry["origin_x"] + col * geometry["pitch_x"]))
            expected_y = int(round(geometry["origin_y"] + row * geometry["pitch_y"]))
            is_filled = _is_green_filled_tile(image, expected_x, expected_y, tile_size)

            if is_filled:
                cx, cy, metrics = expected_x, expected_y, None
            elif cell_key in geometry["seed_cells"]:
                x, y, w, h = geometry["seed_cells"][cell_key]
                cx, cy = int(round(x + w / 2)), int(round(y + h / 2))
                metrics = seed_metrics.get(cell_key)
                if not valid_pale_metrics(metrics):
                    # Text, bonus art, or a partial contour can shift a seed
                    # box away from the true tile center. Re-sample the lattice.
                    refined = _refine_bright_tile_center(
                        gray, saturation, expected_x, expected_y, tile_size
                    )
                    if refined is None:
                        continue
                    cx, cy, metrics = refined
            else:
                # Most lattice positions are empty. Check the predicted center
                # first, and pay for local refinement only near a tile edge.
                cx, cy = expected_x, expected_y
                metrics = _tile_edge_metrics(
                    gray, saturation, expected_x, expected_y, tile_size
                )
                if not valid_pale_metrics(metrics):
                    refined = _refine_bright_tile_center(
                        gray, saturation, expected_x, expected_y, tile_size
                    )
                    if refined is None:
                        continue
                    cx, cy, metrics = refined

            if not is_filled and not valid_pale_metrics(metrics):
                continue

            cell = Cell(row, col)
            tiles[cell] = Tile(
                cell,
                int(round(cx - geometry["tile_width"] / 2)),
                int(round(cy - geometry["tile_height"] / 2)),
                geometry["tile_width"],
                geometry["tile_height"],
                filled=is_filled,
            )

    if len(tiles) < 4:
        return None, float("-inf")
    slots = build_slots(tiles)
    participating = {cell for slot in slots for cell in slot.cells}
    tiles = {cell: tile for cell, tile in tiles.items() if cell in participating}
    slots = build_slots(tiles)
    if len(tiles) < 4 or not slots:
        return None, float("-inf")

    rows = max(cell.row for cell in tiles) + 1
    cols = max(cell.col for cell in tiles) + 1
    layout = GridLayout(rows, cols, tiles, slots)
    layout.detection_polarity = "bright"
    layout.detection_candidates = len(geometry["seed_cells"])
    layout.detection_edge_threshold = round(edge_threshold, 2)
    score = len(tiles) * 100 + len(geometry["seed_cells"]) * 10 + median_edge
    return layout, score



def _mixed_green_layout(image, cfg):
    """Use saturated completed tiles as anchors, not the green background."""
    h,w = image.shape[:2]
    x0,x1 = int(w*cfg.x_min),int(w*cfg.x_max)
    y0,y1 = int(h*cfg.y_min),int(h*cfg.y_max)
    hsv = cv2.cvtColor(image[y0:y1,x0:x1],cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv,(50,190,150),(70,255,255))
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    green = []
    for contour in contours:
        x,y,bw,bh = cv2.boundingRect(contour)
        if (cfg.min_tile_width_ratio*w <= bw <= cfg.max_tile_width_ratio*w
                and cfg.min_tile_height_ratio*w <= bh <= cfg.max_tile_height_ratio*w
                and .85 <= bw/bh <= 1.18
                and cv2.contourArea(contour)/(bw*bh) >= .83):
            green.append((x+x0,y+y0,bw,bh))
    if len(green) < 3:
        return None
    size = float(np.median([min(bw,bh) for _,_,bw,bh in green]))
    green = [b for b in green if all(.85*size <= v <= 1.15*size for v in b[2:])]
    if len(green) < 3:
        return None
    # High thresholds preserve pale square contours without merging foliage.
    pale = []
    for threshold in (195,200,210,220):
        pale.extend(b for b in _find_bright_tile_boxes(image,cfg,threshold)
                    if all(.86*size <= v <= 1.14*size for v in b[2:]))
    seeds = _deduplicate_boxes(green+pale)
    geometry = _bright_grid_geometry(seeds,cfg)
    if geometry is None:
        return None
    ox,oy = geometry["origin_x"],geometry["origin_y"]
    px,py = geometry["pitch_x"],geometry["pitch_y"]
    tw,th = geometry["tile_width"],geometry["tile_height"]
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(image,cv2.COLOR_BGR2HSV)[:,:,1]
    tiles = {}
    for r in range(-1,geometry["rows"]+1):
        for c in range(-1,geometry["cols"]+1):
            x,y = round(ox+c*px),round(oy+r*py)
            if not (x-tw/2 >= x0 and x+tw/2 <= x1
                    and y-th/2 >= y0 and y+th/2 <= y1):
                continue
            filled = any(abs(x-(bx+bw/2)) < px*.18 and abs(y-(by+bh/2)) < py*.18
                         for bx,by,bw,bh in green)
            m = _tile_edge_metrics(gray,sat,x,y,size)
            is_pale = (m is not None and m["inside"] >= 145
                       and m["p25"] >= 155 and m["saturation"] <= 125
                       and sum(v >= 25 for v in m["edge_sides"].values()) >= 3)
            if not filled and not is_pale:
                continue
            cell = Cell(r,c)
            tiles[cell] = Tile(cell,x-tw//2,y-th//2,tw,th,filled=filled)
    if len(tiles) < 6 or sum(t.filled for t in tiles.values()) < 3:
        return None
    # Only return a single connected crossword with all cells participating.
    root = next(iter(tiles))
    seen, queue = {root}, [root]
    while queue:
        c = queue.pop()
        for dr,dc in ((-1,0),(1,0),(0,-1),(0,1)):
            n = Cell(c.row+dr,c.col+dc)
            if n in tiles and n not in seen:
                seen.add(n)
                queue.append(n)
    if len(seen) != len(tiles):
        return None
    from dataclasses import replace
    r0,c0 = min(c.row for c in tiles),min(c.col for c in tiles)
    tiles = {Cell(c.row-r0,c.col-c0):replace(t,cell=Cell(c.row-r0,c.col-c0))
             for c,t in tiles.items()}
    slots = build_slots(tiles)
    if {c for s in slots for c in s.cells} != set(tiles):
        return None
    return GridLayout(max(c.row for c in tiles)+1,max(c.col for c in tiles)+1,tiles,slots)


def _late_green_layout(image, cfg, pale_boxes):
    """Recover a nearly solved board from saturated green square anchors."""
    height, width = image.shape[:2]
    x0, x1 = int(width * cfg.x_min), int(width * cfg.x_max)
    y0, y1 = int(height * cfg.y_min), int(height * cfg.y_max)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (50, 190, 150), (70, 255, 255))
    roi = mask[y0:y1, x0:x1]
    opened = cv2.morphologyEx(roi, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    anchors = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (cfg.min_tile_width_ratio * width <= w <= cfg.max_tile_width_ratio * width
                and cfg.min_tile_height_ratio * width <= h <= cfg.max_tile_height_ratio * width
                and 0.80 <= w / max(h, 1) <= 1.25
                and cv2.contourArea(contour) / max(w * h, 1) >= 0.70):
            continue
        anchors.append((x + x0, y + y0, w, h))
    if len(anchors) < 6:
        return None
    size = float(np.median([min(w, h) for _, _, w, h in anchors]))
    anchors = [b for b in anchors if all(0.80 * size <= z <= 1.22 * size for z in b[2:])]
    if len(anchors) < 6:
        return None
    geometry = _bright_grid_geometry(anchors, cfg)
    if geometry is None:
        return None
    ox, oy = geometry["origin_x"], geometry["origin_y"]
    px, py = geometry["pitch_x"], geometry["pitch_y"]
    tw, th = geometry["tile_width"], geometry["tile_height"]

    def position(row, col):
        return round(ox + col * px), round(oy + row * py)

    def index(x, y):
        return round((y - oy) / py), round((x - ox) / px)

    occupied = {}
    radius = max(8, round(size * 0.35))
    for row in range(int(np.ceil((y0 - oy + th / 2) / py)), int(np.floor((y1 - oy - th / 2) / py)) + 1):
        for col in range(int(np.ceil((x0 - ox + tw / 2) / px)), int(np.floor((x1 - ox - tw / 2) / px)) + 1):
            x, y = position(row, col)
            patch = mask[y-radius:y+radius+1, x-radius:x+radius+1]
            if patch.size and np.mean(patch != 0) >= 0.55:
                occupied[row, col] = True
    if len(occupied) < 8:
        return None

    # A pale tile must independently produce a square contour on the lattice.
    # A dark outline or butterfly can reverse the usual bright-edge contrast.
    for bx, by, bw, bh in pale_boxes:
        if not all(0.65 * size <= z <= 1.20 * size for z in (bw, bh)):
            continue
        cx, cy = bx + bw / 2, by + bh / 2
        row, col = index(cx, cy)
        x, y = position(row, col)
        if abs(x-cx) > px * 0.16 or abs(y-cy) > py * 0.16:
            continue
        if (row, col) in occupied:
            continue
        if x-radius < 0 or x+radius >= width or y-radius < 0 or y+radius >= height:
            continue
        patch = hsv[y-radius:y+radius+1, x-radius:x+radius+1]
        if patch.size and np.mean((patch[:,:,1] < 105) & (patch[:,:,2] > 155)) >= 0.55:
            occupied[row, col] = False

    if not any(not filled for filled in occupied.values()):
        return None
    if sum(occupied.values()) / len(occupied) < 0.75:
        return None

    # Require one connected crossword, not unrelated green decorations.
    root = next(iter(occupied))
    connected = {root}
    stack = [root]
    while stack:
        r, c = stack.pop()
        for neighbor in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
            if neighbor in occupied and neighbor not in connected:
                connected.add(neighbor)
                stack.append(neighbor)
    if len(connected) != len(occupied):
        return None
    r0 = min(r for r,c in occupied)
    c0 = min(c for r,c in occupied)
    tiles = {}
    for (row,col), filled in occupied.items():
        x,y = position(row,col)
        cell = Cell(row-r0,col-c0)
        tiles[cell] = Tile(cell,round(x-tw/2),round(y-th/2),tw,th,filled=filled)
    slots = build_slots(tiles)
    if {cell for slot in slots for cell in slot.cells} != set(tiles):
        return None
    return GridLayout(max(c.row for c in tiles)+1,max(c.col for c in tiles)+1,tiles,slots)


def _save_failure_debug(
    image: np.ndarray,
    cfg: GridDetectionConfig,
    output: str | Path,
) -> Path:
    """Save both threshold polarities so a failed detector is easy to diagnose."""
    height, width = image.shape[:2]
    x0, x1 = int(width * cfg.x_min), int(width * cfg.x_max)
    y0, y1 = int(height * cfg.y_min), int(height * cfg.y_max)
    roi = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    panels = [cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)]
    examples = (
        ("bright 160", 160, cv2.THRESH_BINARY),
        ("bright 185", 185, cv2.THRESH_BINARY),
        ("bright 200", 200, cv2.THRESH_BINARY),
        ("dark 68", 68, cv2.THRESH_BINARY_INV),
        ("dark 108", 108, cv2.THRESH_BINARY_INV),
        ("dark 148", 148, cv2.THRESH_BINARY_INV),
    )
    for label, threshold, polarity in examples:
        mask = cv2.threshold(gray, threshold, 255, polarity)[1]
        panel = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
        cv2.putText(
            panel, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 0, 0), 2
        )
        panels.append(panel)

    panel_h = 260
    resized = []
    for panel in panels:
        scale = panel_h / max(1, panel.shape[0])
        resized.append(cv2.resize(
            panel, (max(1, int(panel.shape[1] * scale)), panel_h)
        ))
    canvas = np.zeros((
        panel_h,
        sum(p.shape[1] for p in resized) + 10 * (len(resized) - 1),
        3,
    ), dtype=np.uint8)
    x = 0
    for panel in resized:
        canvas[:, x:x + panel.shape[1]] = panel
        x += panel.shape[1] + 10

    full = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    cv2.rectangle(full, (x0, y0), (x1, y1), (255, 0, 0), 4)
    full_h = 520
    full = cv2.resize(full, (int(width * full_h / height), full_h))
    full = cv2.cvtColor(full, cv2.COLOR_RGB2BGR)
    canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    out = np.zeros((
        full.shape[0] + canvas.shape[0],
        max(full.shape[1], canvas.shape[1]),
        3,
    ), dtype=np.uint8)
    out[:full.shape[0], :full.shape[1]] = full
    out[full.shape[0]:, :canvas.shape[1]] = canvas
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), out)
    return output_path


def detect_grid(
    source: str | Path | np.ndarray,
    config: GridDetectionConfig | None = None,
    *,
    failure_debug_image: str | Path | None = None,
) -> GridLayout:
    """Detect crossword cells using both dark-tile and pale-tile strategies."""
    cfg = config or GridDetectionConfig()
    if isinstance(source, (str, Path)):
        image = cv2.imread(str(source))
        if image is None:
            raise FileNotFoundError(f"Could not read screenshot: {source}")
    else:
        image = source
    if image is None or image.ndim != 3:
        raise ValueError("Expected a color screenshot (H x W x 3).")

    height, width = image.shape[:2]
    x0, x1 = int(width * cfg.x_min), int(width * cfg.x_max)
    y0, y1 = int(height * cfg.y_min), int(height * cfg.y_max)
    roi = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    best_layout: GridLayout | None = None
    best_score = float("-inf")
    best_threshold = None
    best_polarity = None

    # Existing inverted-threshold path for dark crossword themes.
    for threshold in cfg.threshold_values:
        mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)[1]
        boxes = _boxes_for_mask(mask, cfg, width, x0, y0)
        layout, score = _layout_from_boxes(boxes, cfg)
        if layout is not None and score > best_score:
            best_layout, best_score = layout, score
            best_threshold, best_polarity = threshold, "dark"

    # Merge pale-tile evidence across thresholds. Special icons and letters
    # can hide a tile at one threshold while exposing it at another.
    bright_boxes: list[tuple[int, int, int, int]] = []
    for threshold in cfg.bright_threshold_values:
        bright_boxes.extend(_find_bright_tile_boxes(image, cfg, threshold))

    # A successful swipe can leave only one or two pale cells on the board.
    # At that point pale cells alone cannot anchor the lattice. Use the green
    # completed tiles as equal geometric evidence, then classify each lattice
    # position by its local color in _layout_from_bright_boxes.
    pale_boxes = list(bright_boxes)
    bright_boxes.extend(_find_green_tile_boxes(image, cfg))
    bright_boxes = _deduplicate_boxes(bright_boxes)
    layout, score = _layout_from_bright_boxes(image, bright_boxes, cfg)
    if layout is not None and score > best_score:
        best_layout, best_score = layout, score
        best_threshold, best_polarity = "multi", "bright"

    # A tiny dark-threshold match can be just two glyphs on a real board.
    # Independently reconstruct mixed pale/green boards from stricter anchors.
    mixed = _mixed_green_layout(image, cfg)
    if mixed is not None and (best_layout is None or
                             mixed.occupied_count > best_layout.occupied_count):
        best_layout = mixed
        best_threshold, best_polarity = "mixed-green-anchors", "bright"

    # Keep the usual detector for ordinary boards. If it fails, use a
    # separate late-game strategy that does not depend on pale edge contrast.
    if best_layout is None or best_layout.occupied_count < 4:
        late_layout = _late_green_layout(image, cfg, pale_boxes)
        if late_layout is not None:
            best_layout = late_layout
            best_threshold, best_polarity = "green-anchors", "bright"

    if best_layout is None:
        debug_note = ""
        if failure_debug_image is not None:
            path = _save_failure_debug(image, cfg, failure_debug_image)
            debug_note = f" Diagnostic saved to {path}."
        raise ValueError(
            f"No connected crossword grid detected in {width}x{height} frame "
            f"(ROI x={cfg.x_min:.2f}-{cfg.x_max:.2f}, y={cfg.y_min:.2f}-{cfg.y_max:.2f}; "
            f"tested {len(cfg.threshold_values)} dark and "
            f"{len(cfg.bright_threshold_values)} bright thresholds).{debug_note}"
        )

    best_layout.detection_threshold = best_threshold
    best_layout.detection_polarity = best_polarity
    return best_layout
