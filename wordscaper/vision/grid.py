from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from wordscaper.models import Cell, GridLayout, Tile, build_slots


@dataclass(frozen=True)
class GridDetectionConfig:
    # The board shifts slightly with puzzle dimensions and device scaling.
    # Keep the ROI broad enough to include tall/wide layouts, but stop above
    # the letter wheel and its circular background.
    x_min: float = 0.025
    x_max: float = 0.975
    y_min: float = 0.10
    y_max: float = 0.60
    min_tile_width_ratio: float = 0.055
    max_tile_width_ratio: float = 0.25
    min_tile_height_ratio: float = 0.055
    max_tile_height_ratio: float = 0.25
    min_aspect: float = 0.76
    max_aspect: float = 1.24
    min_fill_ratio: float = 0.40
    row_cluster_fraction: float = 0.48
    # Try a range of absolute and image-relative thresholds. A single
    # percentile threshold is brittle when video brightness/contrast changes.
    threshold_values: tuple[int, ...] = (58, 68, 78, 88, 98, 108, 118, 128, 138, 148, 158, 168, 178)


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


def _boxes_for_mask(mask: np.ndarray, cfg: GridDetectionConfig, width: int, x0: int, y0: int):
    # A small close fills the rounded-corner gaps without joining adjacent tiles.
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

    # Real crossword tiles share a common size. Reject scene objects that
    # happen to be square but are a very different scale.
    med_w = float(np.median([b[2] for b in boxes]))
    med_h = float(np.median([b[3] for b in boxes]))
    consistent = [
        b for b in boxes
        if abs(b[2] - med_w) <= max(5, med_w * 0.28)
        and abs(b[3] - med_h) <= max(5, med_h * 0.28)
    ]
    return consistent


def _layout_from_boxes(boxes: list[tuple[int, int, int, int]], cfg: GridDetectionConfig):
    if len(boxes) < 2:
        return None, float("inf")

    centers_x = [x + w / 2 for x, _, w, _ in boxes]
    centers_y = [y + h / 2 for _, y, _, h in boxes]
    median_tile = float(np.median([min(w, h) for _, _, w, h in boxes]))
    x_centers = _cluster_centers(centers_x, median_tile * cfg.row_cluster_fraction)
    y_centers = _cluster_centers(centers_y, median_tile * cfg.row_cluster_fraction)
    if not x_centers or not y_centers:
        return None, float("inf")

    def infer_pitch(centers: list[float]) -> float:
        if len(centers) <= 1:
            return median_tile * 1.08
        gaps = np.diff(centers)
        plausible = [gap for gap in gaps if median_tile * 0.92 <= gap <= median_tile * 1.70]
        return float(min(plausible)) if plausible else median_tile * 1.08

    x_spacing, y_spacing = infer_pitch(x_centers), infer_pitch(y_centers)
    if x_spacing <= 0 or y_spacing <= 0:
        return None, float("inf")

    normalized_w = int(round(np.median([b[2] for b in boxes])))
    normalized_h = int(round(np.median([b[3] for b in boxes])))
    raw_tiles: dict[Cell, Tile] = {}
    residuals: list[float] = []
    for x, y, w, h in boxes:
        cx, cy = x + w / 2, y + h / 2
        col = int(round((cx - x_centers[0]) / x_spacing))
        row = int(round((cy - y_centers[0]) / y_spacing))
        expected_x = x_centers[0] + col * x_spacing
        expected_y = y_centers[0] + row * y_spacing
        dx, dy = abs(cx - expected_x), abs(cy - expected_y)
        if dx > x_spacing * 0.30 or dy > y_spacing * 0.30:
            continue
        cell = Cell(row, col)
        if cell not in raw_tiles:
            raw_tiles[cell] = Tile(
                cell,
                int(round(expected_x - normalized_w / 2)),
                int(round(expected_y - normalized_h / 2)),
                normalized_w,
                normalized_h,
            )
            residuals.append(dx / x_spacing + dy / y_spacing)

    if len(raw_tiles) < 2:
        return None, float("inf")

    # Do not assume every word group touches every other group: some game
    # layouts contain separated runs. Remove only cells that cannot participate
    # in any across/down word, which are much more likely to be scene noise.
    tiles = raw_tiles
    slots = build_slots(tiles)
    participating = {cell for slot in slots for cell in slot.cells}
    tiles = {cell: tile for cell, tile in tiles.items() if cell in participating}
    slots = build_slots(tiles)
    if len(tiles) < 2 or not slots:
        return None, float("inf")

    rows = max(cell.row for cell in tiles) + 1
    cols = max(cell.col for cell in tiles) + 1
    layout = GridLayout(rows, cols, tiles, slots)
    residual = float(np.mean(residuals)) if residuals else 1.0
    # Prefer the largest plausible crossword, then the tightest grid.
    score = len(tiles) * 100 + len(slots) * 5 - residual * 10
    return layout, score


def _save_failure_debug(image: np.ndarray, cfg: GridDetectionConfig, output: str | Path) -> Path:
    """Write one composite image that shows the ROI and threshold sweep."""
    height, width = image.shape[:2]
    x0, x1 = int(width * cfg.x_min), int(width * cfg.x_max)
    y0, y1 = int(height * cfg.y_min), int(height * cfg.y_max)
    roi = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    panels = [cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)]
    for threshold in (68, 88, 108, 128, 148, 168):
        mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)[1]
        mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
        cv2.putText(mask, f"threshold {threshold}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 0, 0), 2)
        panels.append(mask)
    panel_h = 260
    resized = []
    for panel in panels:
        scale = panel_h / max(1, panel.shape[0])
        resized.append(cv2.resize(panel, (max(1, int(panel.shape[1] * scale)), panel_h)))
    canvas = np.zeros((panel_h, sum(p.shape[1] for p in resized) + 10 * (len(resized) - 1), 3), dtype=np.uint8)
    x = 0
    for panel in resized:
        canvas[:, x:x + panel.shape[1]] = panel
        x += panel.shape[1] + 10
    # Include a full-screen ROI box above the diagnostic strip.
    full = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    cv2.rectangle(full, (x0, y0), (x1, y1), (255, 0, 0), 4)
    full_h = 520
    full = cv2.resize(full, (int(width * full_h / height), full_h))
    full = cv2.cvtColor(full, cv2.COLOR_RGB2BGR)
    canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    out = np.zeros((full.shape[0] + canvas.shape[0], max(full.shape[1], canvas.shape[1]), 3), dtype=np.uint8)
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
    """Detect occupied crossword cells with a threshold sweep and grid scoring."""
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
    percentile_threshold = int(np.clip(float(np.percentile(gray, 20)) + 21, 55, 180))
    thresholds = sorted(set(cfg.threshold_values + (percentile_threshold,)))

    best_layout = None
    best_score = float("-inf")
    best_boxes: list[tuple[int, int, int, int]] = []
    best_threshold = None
    for threshold in thresholds:
        mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)[1]
        boxes = _boxes_for_mask(mask, cfg, width, x0, y0)
        layout, score = _layout_from_boxes(boxes, cfg)
        if layout is not None and score > best_score:
            best_layout, best_score = layout, score
            best_boxes, best_threshold = boxes, threshold

    if best_layout is None:
        debug_note = ""
        if failure_debug_image is not None:
            path = _save_failure_debug(image, cfg, failure_debug_image)
            debug_note = f" Diagnostic saved to {path}."
        raise ValueError(
            f"No connected crossword grid detected in {width}x{height} frame "
            f"(ROI x={cfg.x_min:.2f}-{cfg.x_max:.2f}, y={cfg.y_min:.2f}-{cfg.y_max:.2f}; "
            f"tested {len(thresholds)} thresholds).{debug_note}"
        )

    best_layout.detection_threshold = best_threshold
    best_layout.detection_candidates = len(best_boxes)
    return best_layout
