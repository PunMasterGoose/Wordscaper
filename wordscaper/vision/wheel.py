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


def _wheel_text_polarity(gray: np.ndarray, center_y_ratio: float = 0.72) -> str:
    """Choose the ink polarity from the wheel disc, not the surrounding scene.

    Pale translucent wheels use dark glyphs; dark wheels use bright glyphs.
    Running both threshold polarities on a pale wheel mistakes forest highlights
    inside the disc for extra letters.
    """
    height, width = gray.shape[:2]
    y0 = max(0, int(height * (center_y_ratio - 0.03)))
    y1 = min(height, int(height * (center_y_ratio + 0.03)))
    x0, x1 = int(width * 0.43), int(width * 0.57)
    probe = gray[y0:y1, x0:x1]
    if probe.size == 0:
        return "dark"
    return "dark" if float(np.median(probe)) >= 150 else "bright"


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

    polarity = _wheel_text_polarity(gray, center_y_ratio)
    values = (
        (35, 45, 55, 65, 75, 85, 95, 105, 115)
        if polarity == "dark"
        else (160, 170, 180, 190, 200, 210, 220, 230, 240)
    )
    threshold_type = (
        cv2.THRESH_BINARY_INV if polarity == "dark" else cv2.THRESH_BINARY
    )
    candidates: list[tuple[int, int, int, int, str, int, int]] = []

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
                # Real glyph centers sit on the wheel's letter ring. The
                # broad ellipse admitted rim/background fragments that caused
                # dozens of unnecessary Tesseract launches on a single scan.
                if not (0.30 <= ellipse <= 0.72):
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
    color_mask = (
        (value < 100) & (saturation < 90)
        if polarity == "dark"
        else (value > 205) & (saturation < 90)
    )
    for color_mask in (color_mask,):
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
            if not (0.30 <= ellipse <= 0.72):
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
    """Read isolated wheel glyphs in one Tesseract process.

    One glyph is placed on each row of a contact sheet. The narrow uppercase I
    is recognized geometrically, while Tesseract reads the remaining glyphs
    together. If segmentation is ambiguous, the caller falls back to the
    slower per-glyph voting path.
    """
    height, width = image.shape[:2]
    results: list[tuple[str, float] | None] = [None] * len(boxes)
    pending: list[tuple[int, np.ndarray]] = []

    for index, (x, y, box_width, box_height) in enumerate(boxes):
        if (
            box_height >= 0.045 * height
            and box_width / max(box_height, 1) <= 0.25
            and box_width <= 0.045 * width
        ):
            results[index] = ("I", 95.0)
            continue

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
        if float(np.median(gray)) < 127:
            threshold = cv2.bitwise_not(threshold)
        foreground = cv2.findNonZero(255 - threshold)
        if foreground is None:
            return None
        bx, by, bw, bh = cv2.boundingRect(foreground)
        glyph = threshold[by:by + bh, bx:bx + bw]
        scale = min(100 / max(1, bh), 100 / max(1, bw))
        resized = cv2.resize(
            glyph,
            (max(1, round(bw * scale)), max(1, round(bh * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
        pending.append((index, resized))

    if not pending:
        return [item for item in results if item is not None]

    cell_width, cell_height, gap = 160, 140, 18
    sheet = np.full(
        (len(pending) * cell_height + (len(pending) - 1) * gap, cell_width),
        255,
        dtype=np.uint8,
    )
    for row, (_, glyph) in enumerate(pending):
        x0 = (cell_width - glyph.shape[1]) // 2
        y0 = row * (cell_height + gap) + (cell_height - glyph.shape[0]) // 2
        sheet[y0:y0 + glyph.shape[0], x0:x0 + glyph.shape[1]] = glyph

    data = pytesseract.image_to_data(
        sheet,
        config=(
            "--psm 6 "
            "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        ),
        output_type=pytesseract.Output.DICT,
    )
    readings: list[tuple[int, str, float]] = []
    for token, confidence, top in zip(
        data["text"], data["conf"], data["top"]
    ):
        value = "".join(char for char in token.strip().upper() if char.isalpha())
        try:
            score = float(confidence)
        except (TypeError, ValueError):
            continue
        if len(value) == 1 and score >= min_confidence:
            readings.append((int(top), value, score))

    readings.sort(key=lambda item: item[0])
    if len(readings) != len(pending):
        return None
    for (index, _), (_, letter, confidence) in zip(pending, readings):
        results[index] = (letter, confidence)
    if any(item is None for item in results):
        return None
    return [item for item in results if item is not None]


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

    # The wheel shifts vertically with the game layout. Its central disc is
    # dark in the classic theme and pale in the forest theme, so sample the
    # center to choose the likely wheel position before running expensive OCR.
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    probe = gray[
        int(height * 0.70):int(height * 0.78),
        int(width * 0.43):int(width * 0.57),
    ]
    preferred_center = 0.755 if float(np.median(probe)) > 150 else 0.72
    alternatives: list[list[WheelLetter]] = []
    for center_y_ratio in (preferred_center, 0.72 if preferred_center == 0.755 else 0.755):
        boxes = _letter_components(image, center_y_ratio=center_y_ratio)
        recognized_items = _read_glyph_batch(image, boxes)
        if recognized_items is None:
            # Preserve the proven multi-pass reader as a safety fallback.
            recognized_items = [
                _read_single_glyph(image, box) for box in boxes
            ]
        letters: list[WheelLetter] = []
        for (x, y, box_width, box_height), recognized in zip(boxes, recognized_items):
            if recognized is None:
                continue
            letter, confidence = recognized
            letters.append(WheelLetter(
                letter, x, y, box_width, box_height, confidence
            ))
        letters.sort(key=lambda item: (item.center[1], item.center[0]))
        alternatives.append(letters)

    # Do not stop merely because the first vertical-center estimate finds
    # three valid glyphs. A five-letter wheel can be partially clipped by a
    # slightly misplaced ellipse, and the second estimate may recover the
    # missing outer letters. Compare both complete candidate sets.
    return max(
        alternatives,
        key=lambda items: (
            len(items),
            sum(item.confidence or 0.0 for item in items),
        ),
    )
