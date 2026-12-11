from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from wordscaper.models import Cell, GridLayout, Tile, build_slots


@dataclass(frozen=True)
class GridDetectionConfig:
    # Wordscapes' crossword is in the upper-middle of the screen. The ROI
    # excludes the lower letter wheel and most decorative UI.
    x_min: float = 0.04
    x_max: float = 0.96
    y_min: float = 0.12
    y_max: float = 0.55
    min_tile_width_ratio: float = 0.065
    max_tile_width_ratio: float = 0.25
    min_tile_height_ratio: float = 0.065
    max_tile_height_ratio: float = 0.25
    min_aspect: float = 0.78
    max_aspect: float = 1.22
    min_fill_ratio: float = 0.48
    row_cluster_fraction: float = 0.45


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


def _find_tile_boxes(image: np.ndarray, cfg: GridDetectionConfig) -> list[tuple[int, int, int, int]]:
    height, width = image.shape[:2]
    x0, x1 = int(width * cfg.x_min), int(width * cfg.x_max)
    y0, y1 = int(height * cfg.y_min), int(height * cfg.y_max)
    roi = image[y0:y1, x0:x1]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    # The tiles are consistently darker than the scenery. A percentile-based
    # threshold tolerates small differences in brightness between captures.
    percentile = float(np.percentile(gray, 20))
    threshold = int(np.clip(percentile + 21, 76, 108))
    mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)[1]
    # Keep the closing kernel smaller than the gap between neighboring tiles.
    kernel_size = max(3, int(round(width * 0.006)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        aspect = w / max(h, 1)
        contour_area = cv2.contourArea(contour)
        fill = contour_area / max(w * h, 1)
        if not (cfg.min_tile_width_ratio * width <= w <= cfg.max_tile_width_ratio * width):
            continue
        if not (cfg.min_tile_height_ratio * width <= h <= cfg.max_tile_height_ratio * width):
            continue
        if not (cfg.min_aspect <= aspect <= cfg.max_aspect):
            continue
        if fill < cfg.min_fill_ratio:
            continue
        boxes.append((x + x0, y + y0, w, h))

    # Remove duplicate detections caused by antialiased/shadow contours.
    boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
    kept: list[tuple[int, int, int, int]] = []
    for box in boxes:
        x, y, w, h = box
        cx, cy = x + w / 2, y + h / 2
        if any(
            abs(cx - (kx + kw / 2)) < min(w, kw) * 0.45
            and abs(cy - (ky + kh / 2)) < min(h, kh) * 0.45
            for kx, ky, kw, kh in kept
        ):
            continue
        kept.append(box)
    return kept


def detect_grid(
    source: str | Path | np.ndarray,
    config: GridDetectionConfig | None = None,
) -> GridLayout:
    """Detect the occupied crossword cells and infer the changing grid shape."""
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
    boxes = _find_tile_boxes(image, cfg)
    if len(boxes) < 2:
        raise ValueError(
            f"Only detected {len(boxes)} crossword tiles. Try adjusting the grid ROI or threshold."
        )

    centers_x = [x + w / 2 for x, _, w, _ in boxes]
    centers_y = [y + h / 2 for _, y, _, h in boxes]
    median_tile = float(np.median([min(w, h) for _, _, w, h in boxes]))
    x_centers = _cluster_centers(centers_x, median_tile * cfg.row_cluster_fraction)
    y_centers = _cluster_centers(centers_y, median_tile * cfg.row_cluster_fraction)

    if not x_centers or not y_centers:
        raise ValueError("Could not infer crossword row/column spacing from detected tiles.")

    def infer_pitch(centers: list[float]) -> float:
        if len(centers) <= 1:
            return median_tile * 1.08
        gaps = np.diff(centers)
        # Prefer a one-cell gap. If a whole row/column is absent, the observed
        # gap can be two or more pitches, so fall back to the tile-plus-gutter
        # estimate rather than collapsing the missing crossword coordinate.
        plausible = [gap for gap in gaps if median_tile * 0.95 <= gap <= median_tile * 1.65]
        return float(min(plausible)) if plausible else median_tile * 1.08

    x_spacing = infer_pitch(x_centers)
    y_spacing = infer_pitch(y_centers)
    if x_spacing <= 0 or y_spacing <= 0:
        raise ValueError("Invalid inferred crossword spacing.")

    tiles: dict[Cell, Tile] = {}
    normalized_w = int(round(np.median([b[2] for b in boxes])))
    normalized_h = int(round(np.median([b[3] for b in boxes])))
    for x, y, w, h in boxes:
        cx, cy = x + w / 2, y + h / 2
        col = int(round((cx - x_centers[0]) / x_spacing))
        row = int(round((cy - y_centers[0]) / y_spacing))
        expected_x = x_centers[0] + col * x_spacing
        expected_y = y_centers[0] + row * y_spacing
        if abs(cx - expected_x) > x_spacing * 0.28 or abs(cy - expected_y) > y_spacing * 0.28:
            continue
        cell = Cell(row, col)
        if cell not in tiles:
            # Snap each box to the inferred lattice. This prevents small
            # decorations/shadows from nudging a detected tile's center.
            snapped_x = int(round(expected_x - normalized_w / 2))
            snapped_y = int(round(expected_y - normalized_h / 2))
            tiles[cell] = Tile(cell, snapped_x, snapped_y, normalized_w, normalized_h)

    if len(tiles) < 2:
        raise ValueError("Detected tile shapes, but could not map them to a consistent grid.")

    rows = max(cell.row for cell in tiles) + 1
    cols = max(cell.col for cell in tiles) + 1
    return GridLayout(rows, cols, tiles, build_slots(tiles))
