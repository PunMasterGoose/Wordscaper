from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pytesseract

from wordscaper.vision.tesseract import resolve_tesseract_cmd


@dataclass(frozen=True)
class WheelLetter:
    letter: str
    x: int
    y: int
    width: int
    height: int
    confidence: float | None = None

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.width // 2, self.y + self.height // 2)


def _wheel_region_mask(image: np.ndarray, center_y_ratio: float = 0.72) -> np.ndarray:
    """Mask the lower-center wheel so forest texture and nearby controls are ignored."""
    height, width = image.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    # Tighter ellipse around the actual letter ring. The old mask reached
    # the wheel rim, star button, gift overlay, and forest background.
    cv2.ellipse(
        mask,
        (int(width * 0.50), int(height * center_y_ratio)),
        (int(width * 0.29), int(height * 0.145)),
        0,
        0,
        360,
        255,
        -1,
    )
    return mask


def _intersection_over_union(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> float:
    x, y, w, h = first
    ox, oy, ow, oh = second
    ix0, iy0 = max(x, ox), max(y, oy)
    ix1, iy1 = min(x + w, ox + ow), min(y + h, oy + oh)
    intersection = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    smaller = min(w * h, ow * oh)
    # Component fragments can overlap most of a real glyph without having a
    # high IoU. Compare overlap against the smaller component to suppress them.
    return intersection / smaller if smaller else 0.0


def _letter_components(
    image: np.ndarray,
    *,
    center_y_ratio: float = 0.72,
) -> list[tuple[int, int, int, int]]:
    """Find wheel glyphs in either light-on-dark or dark-on-light themes.

    Wordscapes themes vary: some wheels show white glyphs on a dark translucent
    disc, while others show black glyphs on a pale translucent disc. Restrict
    segmentation to the wheel ellipse and sweep both contrast polarities.
    """
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    wheel_mask = _wheel_region_mask(image, center_y_ratio)

    thresholds = (
        ("dark", (35, 45, 55, 65, 75, 85, 95, 105, 115)),
        ("bright", (160, 170, 180, 190, 200, 210, 220, 230, 240)),
    )
    candidates: list[tuple[int, int, int, int, str, int, int]] = []

    for polarity, values in thresholds:
        threshold_type = (
            cv2.THRESH_BINARY_INV if polarity == "dark" else cv2.THRESH_BINARY
        )
        for threshold in values:
            binary = cv2.threshold(gray, threshold, 255, threshold_type)[1]
            binary = cv2.bitwise_and(binary, wheel_mask)
            count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
            for index in range(1, count):
                x, y, box_width, box_height, area = stats[index]
                if not (max(8, 0.012 * width) <= box_width <= 0.14 * width):
                    continue
                if not (0.040 * height <= box_height <= 0.10 * height):
                    continue
                if area < 0.0003 * width * height:
                    continue
                aspect = box_width / max(box_height, 1)
                if not (0.08 <= aspect <= 1.35):
                    continue
                center_x = x + box_width / 2
                center_y = y + box_height / 2
                ellipse = (
                    ((center_x - width * 0.50) / (width * 0.29)) ** 2
                    + ((center_y - height * center_y_ratio) / (height * 0.145)) ** 2
                )
                if ellipse > 0.94:
                    continue
                candidates.append((
                    int(x), int(y), int(box_width), int(box_height),
                    polarity, threshold, int(area),
                ))

    # Threshold sweeps rediscover the same glyph. Keep the first, cleanest
    # low-threshold component and discard overlapping copies.
    candidates.sort(key=lambda item: (0 if item[4] == "dark" else 1, item[5], -item[6]))
    boxes: list[tuple[int, int, int, int]] = []
    for x, y, box_width, box_height, _, _, _ in candidates:
        box = (x, y, box_width, box_height)
        if any(_intersection_over_union(box, kept) >= 0.50 for kept in boxes):
            continue
        boxes.append(box)

    # Forest texture can merge with dark glyphs in a global grayscale
    # threshold. Add low-saturation ink components as a secondary source,
    # but never let them replace a component already found by the threshold
    # sweep.
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    color_masks = (
        (value < 100) & (saturation < 90),
        (value > 205) & (saturation < 90),
    )
    for color_mask in color_masks:
        binary = (color_mask.astype(np.uint8) * 255)
        binary = cv2.bitwise_and(binary, wheel_mask)
        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)),
        )
        count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        for index in range(1, count):
            x, y, box_width, box_height, area = stats[index]
            if not (max(8, 0.012 * width) <= box_width <= 0.14 * width):
                continue
            if not (0.032 * height <= box_height <= 0.10 * height):
                continue
            if area < 0.0002 * width * height:
                continue
            aspect = box_width / max(box_height, 1)
            if not (0.08 <= aspect <= 1.35):
                continue
            center_x = x + box_width / 2
            center_y = y + box_height / 2
            ellipse = (
                ((center_x - width * 0.50) / (width * 0.29)) ** 2
                + ((center_y - height * center_y_ratio) / (height * 0.145)) ** 2
            )
            if ellipse > 0.94:
                continue
            box = (int(x), int(y), int(box_width), int(box_height))
            if any(_intersection_over_union(box, kept) >= 0.50 for kept in boxes):
                continue
            boxes.append(box)

    return boxes


def _read_single_glyph(
    image: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    min_confidence: float = 25.0,
) -> tuple[str, float] | None:
    height, width = image.shape[:2]
    x, y, box_width, box_height = box

    # A single narrow vertical stem is the Wordscapes uppercase I. Tesseract
    # often drops it or calls it T, especially on a translucent wheel.
    if (
        box_height >= 0.045 * height
        and box_width / max(box_height, 1) <= 0.25
        and box_width <= 0.045 * width
    ):
        return "I", 95.0

    pad = max(8, int(round(width * 0.018)))
    crop = image[
        max(0, y - pad) : min(height, y + box_height + pad),
        max(0, x - pad) : min(width, x + box_width + pad),
    ]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    enlarged = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    _, otsu = cv2.threshold(
        enlarged, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    # Evaluate both Otsu polarities with both single-glyph segmentation modes.
    # Majority support avoids a single high-confidence but incorrect reading.
    variants = [otsu, cv2.bitwise_not(otsu)]
    votes: dict[str, list[float]] = {}
    for variant in variants:
        for psm in (10, 13):
            data = pytesseract.image_to_data(
                variant,
                config=(
                    f"--psm {psm} "
                    "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                ),
                output_type=pytesseract.Output.DICT,
            )
            for text, confidence in zip(data["text"], data["conf"]):
                value = text.strip().upper()
                try:
                    score = float(confidence)
                except (TypeError, ValueError):
                    continue
                if len(value) == 1 and value.isalpha() and score >= min_confidence:
                    votes.setdefault(value, []).append(score)

    if not votes:
        return None
    best_letter, best_scores = max(
        votes.items(),
        key=lambda item: (
            len(item[1]),
            sum(item[1]) / len(item[1]),
            max(item[1]),
        ),
    )
    return best_letter, max(best_scores)




def _read_glyph_batch(
    image: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    *,
    min_confidence: float = 25.0,
) -> list[tuple[str, float]] | None:
    """Recognize all isolated wheel glyphs in one Tesseract process."""
    height, width = image.shape[:2]
    narrow_i = []
    other_boxes = []
    for index, (x, y, box_width, box_height) in enumerate(boxes):
        is_i = (
            box_height >= 0.045 * height
            and box_width / max(box_height, 1) <= 0.25
            and box_width <= 0.045 * width
        )
        if is_i:
            narrow_i.append(index)
        else:
            other_boxes.append((index, (x, y, box_width, box_height)))

    if not other_boxes:
        return [("I", 95.0) for _ in boxes]

    cell_width, cell_height, gap = 150, 140, 28
    canvas = np.full(
        (cell_height, len(other_boxes) * cell_width + (len(other_boxes) - 1) * gap),
        255,
        dtype=np.uint8,
    )
    for cell_index, (_, (x, y, box_width, box_height)) in enumerate(other_boxes):
        pad = max(8, int(round(width * 0.018)))
        crop = image[
            max(0, y - pad):min(height, y + box_height + pad),
            max(0, x - pad):min(width, x + box_width + pad),
        ]
        if crop.size == 0:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        _, threshold = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        # Normalize both supported themes to dark ink on white.
        if float(np.median(gray)) < 127:
            threshold = cv2.bitwise_not(threshold)
        points = cv2.findNonZero(255 - threshold)
        if points is None:
            return None
        bx, by, bw, bh = cv2.boundingRect(points)
        glyph = threshold[by:by + bh, bx:bx + bw]
        scale = min(105 / max(1, bh), 118 / max(1, bw))
        resized = cv2.resize(
            glyph,
            (max(1, round(bw * scale)), max(1, round(bh * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
        cell_x = cell_index * (cell_width + gap)
        x0 = cell_x + (cell_width - resized.shape[1]) // 2
        y0 = (cell_height - resized.shape[0]) // 2
        canvas[y0:y0 + resized.shape[0], x0:x0 + resized.shape[1]] = resized

    data = pytesseract.image_to_data(
        canvas,
        config=(
            "--psm 7 "
            "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ "
            "-c preserve_interword_spaces=1"
        ),
        output_type=pytesseract.Output.DICT,
    )
    tokens: list[str] = []
    confidences: list[float] = []
    for token, confidence in zip(data["text"], data["conf"]):
        value = "".join(char for char in token.strip().upper() if char.isalpha())
        try:
            score = float(confidence)
        except (TypeError, ValueError):
            continue
        if value:
            tokens.append(value)
            confidences.append(score)

    recognized = "".join(tokens)
    if (
        len(recognized) != len(other_boxes)
        or any(not char.isalpha() for char in recognized)
        or not confidences
        or max(confidences) < min_confidence
    ):
        return None

    shared_confidence = max(confidences)
    result: list[tuple[str, float] | None] = [None] * len(boxes)
    for index in narrow_i:
        result[index] = ("I", 95.0)
    for (index, _), letter in zip(other_boxes, recognized):
        result[index] = (letter, shared_confidence)
    if any(item is None for item in result):
        return None
    return [item for item in result if item is not None]


def detect_wheel_letters(
    source: str | Path | np.ndarray,
    *,
    tesseract_cmd: str | None = None,
) -> list[WheelLetter]:
    """Segment and OCR each individual wheel letter, preserving duplicates.

    Both white-on-dark and dark-on-light letter wheels are supported. OCR is
    applied to each isolated glyph, so repeated letters remain separate and
    retain their own screen coordinates.
    """
    if isinstance(source, (str, Path)):
        image = cv2.imread(str(source))
        if image is None:
            raise FileNotFoundError(f"Could not read screenshot: {source}")
    else:
        image = source
    if image is None or image.ndim != 3:
        raise ValueError("Expected a color screenshot (H x W x 3).")

    resolved_tesseract = resolve_tesseract_cmd(tesseract_cmd, required=True)
    pytesseract.pytesseract.tesseract_cmd = resolved_tesseract

    # Try the usual wheel position first. A single batched OCR pass reads all
    # five glyphs together; only ambiguous boards pay for slower per-glyph OCR.
    alternatives: list[list[WheelLetter]] = []
    for center_y_ratio in (0.72, 0.755):
        boxes = _letter_components(image, center_y_ratio=center_y_ratio)
        if len(boxes) < 4:
            continue
        recognized = _read_glyph_batch(image, boxes)
        if recognized is None:
            recognized = [
                _read_single_glyph(image, box)
                for box in boxes
            ]
        letters = []
        for (x, y, box_width, box_height), item in zip(boxes, recognized):
            if item is None:
                continue
            letter, confidence = item
            letters.append(WheelLetter(
                letter, x, y, box_width, box_height, confidence
            ))
        letters.sort(key=lambda item: (item.center[1], item.center[0]))
        alternatives.append(letters)
        if len(letters) == 5 and len(boxes) == 5:
            return letters

    if not alternatives:
        return []
    return max(
        alternatives,
        key=lambda items: (
            len(items),
            sum(item.confidence or 0.0 for item in items),
        ),
    )
