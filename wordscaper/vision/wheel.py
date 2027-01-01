from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from time import monotonic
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


class NoPlayableWheel(ValueError):
    """A navigation/background frame is not a regular puzzle."""


def valid_wheel_ring(centers, shape):
    """Require a complete, evenly spaced physical letter ring."""
    if not 3 <= len(centers) <= 8:
        return False
    h,w = shape[:2]
    points = np.array(centers, dtype=float)
    if len(set(map(tuple, points))) != len(points):
        return False
    # Fit the circle rather than averaging glyph centers: the average
    # shifts toward an incomplete wheel and hides its oversized angular gap.
    origin = points.mean(axis=0)
    relative = points-origin
    fit, _, rank, _ = np.linalg.lstsq(
        np.column_stack((2*relative, np.ones(len(points)))),
        np.sum(relative**2, axis=1), rcond=None,
    )
    if rank < 3:
        return False
    center = origin+fit[:2]
    if abs(center[0]/w-.5) > .065 or not .64 < center[1]/h < .85:
        return False
    offset = points-center
    radius = np.linalg.norm(offset,axis=1)
    if radius.min() < .13*w or radius.max() > .34*w or radius.max()/radius.min() > 1.5:
        return False
    angles = np.sort(np.arctan2(offset[:,1],offset[:,0]))
    gaps = np.diff(np.r_[angles,angles[0]+2*np.pi])
    step = 2*np.pi/len(centers)
    return bool(gaps.min() > .50*step and gaps.max() < 1.55*step)


class WheelReadCache:
    """Per-session reuse only when every pixel of the wheel ROI is unchanged."""
    def __init__(self):
        self.reads = {}

    @staticmethod
    def key(image, cmd):
        h,w = image.shape[:2]
        roi = image[round(.55*h):round(.96*h),round(.17*w):round(.83*w)]
        return (image.shape,cmd,sha256(roi.tobytes()).digest())

    def get(self,key):
        item = self.reads.get(key)
        if item is not None and monotonic()-item[0] <= 12:
            return list(item[1])
        return None

    def put(self,key,letters):
        # Exact-pixel caching is useful for repeat recovery, but never cache
        # low-confidence or empty scans.
        if 3 <= len(letters) <= 8 and all((g.confidence or 0) >= 55 for g in letters):
            if len(self.reads) >= 4 and key not in self.reads:
                self.reads.pop(next(iter(self.reads)))
            self.reads[key] = (monotonic(),tuple(letters))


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
    """Find wheel glyphs using only the contrast polarity of the wheel disc.

    Pale wheels use dark glyphs and dark wheels use bright glyphs. Applying
    both polarities to a pale wheel mistakes forest highlights for letters.
    """
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    wheel_mask = _wheel_region_mask(image, center_y_ratio)

    polarity = _wheel_text_polarity(gray, center_y_ratio)
    cx,cy = int(width*.50),int(height*center_y_ratio)
    rx,ry = int(width*.29),int(height*.145)
    x0,x1 = max(0,cx-rx-2),min(width,cx+rx+3)
    y0,y1 = max(0,cy-ry-2),min(height,cy+ry+3)
    gray = gray[y0:y1,x0:x1]
    wheel_mask = wheel_mask[y0:y1,x0:x1]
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
            x,y = x+x0,y+y0
            if not (max(8, 0.012 * width) <= box_width <= 0.18 * width):
                continue
            if not (0.040 * height <= box_height <= 0.10 * height):
                continue
            if area < 0.0003 * width * height:
                continue
            aspect = box_width / max(box_height, 1)
            if not (0.08 <= aspect <= 1.65):
                continue
            center_x = x + box_width / 2
            center_y = y + box_height / 2
            ellipse = (
                ((center_x - width * 0.50) / (width * 0.29)) ** 2
                + ((center_y - height * center_y_ratio) / (height * 0.145)) ** 2
            )
            if not (0.30 <= ellipse <= 0.72):
                continue
            candidates.append((
                int(x), int(y), int(box_width), int(box_height),
                polarity, threshold, int(area),
            ))

    # Threshold sweeps rediscover the same glyph. Keep the first, cleanest
    # low-threshold component and discard overlapping copies.
    candidates.sort(key=lambda item: (item[5], -item[6]))
    boxes: list[tuple[int, int, int, int]] = []
    for x, y, box_width, box_height, _, _, _ in candidates:
        box = (x, y, box_width, box_height)
        if any(_intersection_over_union(box, kept) >= 0.50 for kept in boxes):
            continue
        boxes.append(box)

    # A color-space pass recovers glyphs whose strokes were fragmented by
    # global grayscale thresholding. Keep the same selected polarity so
    # opposite-polarity forest texture cannot become phantom glyphs.
    hsv = cv2.cvtColor(image[y0:y1,x0:x1], cv2.COLOR_BGR2HSV)
    _, saturation, value = cv2.split(hsv)
    color_mask = (
        (value < 100) & (saturation < 90)
        if polarity == "dark"
        else (value > 205) & (saturation < 90)
    )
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
        x,y = x+x0,y+y0
        if not (max(8, 0.012 * width) <= box_width <= 0.18 * width):
            continue
        if not (0.032 * height <= box_height <= 0.10 * height):
            continue
        if area < 0.0002 * width * height:
            continue
        aspect = box_width / max(box_height, 1)
        if not (0.08 <= aspect <= 1.65):
            continue
        center_x = x + box_width / 2
        center_y = y + box_height / 2
        ellipse = (
            ((center_x - width * 0.50) / (width * 0.29)) ** 2
            + ((center_y - height * center_y_ratio) / (height * 0.145)) ** 2
        )
        # During the compact wheel animation, the top and bottom glyphs
        # sit just inside the normal ellipse. Keep the color pass strict.
        if not (0.24 <= ellipse <= 0.72):
            continue
        box = (int(x), int(y), int(box_width), int(box_height))
        if any(_intersection_over_union(box, kept) >= 0.50 for kept in boxes):
            continue
        boxes.append(box)

    return boxes


def _looks_like_p(image, box):
    """Recognize a capital P from its ink silhouette, not its scenery.

    A genuine P has a full left stem, a closed upper bowl and no lower-right
    ink. A D has a lower bowl and an R has a diagonal leg. Require this
    distinctive geometry at two contrast thresholds; otherwise leave OCR alone.
    """
    x, y, w, h = box
    if not .42 <= w / max(h, 1) <= .95 or min(w, h) < 12:
        return False
    crop = image[y:y+h, x:x+w].mean(axis=2)
    pad = max(3, round(h * .10))
    outer = image[max(0,y-pad):y+h+pad, max(0,x-pad):x+w+pad].mean(axis=2)
    if not crop.size or not outer.size:
        return False
    bg = float(np.median(outer))
    def shape(threshold, bright):
        ink = crop >= threshold if bright else crop <= threshold
        ys, xs = np.nonzero(ink)
        if not len(xs):
            return False
        ink = ink[ys.min():ys.max()+1, xs.min():xs.max()+1]
        ih, iw = ink.shape
        if ih < .86*h or iw < .85*w or not .25 < ink.mean() < .66:
            return False

        def density(y0,y1,x0,x1):
            area = ink[int(y0*ih):int(y1*ih),int(x0*iw):int(x1*iw)]
            return float(area.mean()) if area.size else 0.0

        return (density(.08,.92,.03,.18) > .82
                and density(.67,.96,.47,.97) < .065
                and density(.14,.43,.72,.94) > .67
                and density(.17,.43,.34,.60) < .17
                and density(.02,.14,.24,.65) > .70
                and density(.43,.66,.22,.68) > .46
                and density(.72,.96,.02,.22) > .85)

    # Medium-tone wheel faces can carry white OR black glyphs. Check
    # both polarities with local contrast and the strict silhouette tests.
    bright_thresholds = (max(190,bg+42),max(215,bg+58))
    dark_thresholds = (min(90,bg-42),min(65,bg-58))
    return (all(shape(t, True) for t in bright_thresholds)
            or all(shape(t, False) for t in dark_thresholds))


def _correct_glyph_shape(image, box, reading):
    if (reading is None or reading[0] in "PDBRF") and _looks_like_p(image, box):
        return "P", 97.0
    return reading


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
    inverse = cv2.bitwise_not(otsu)
    votes: dict[str, list[float]] = {}
    passes = ((otsu,10),(inverse,13),(otsu,13),(inverse,10))
    strong_votes = []
    for index,(variant,psm) in enumerate(passes):
        data = pytesseract.image_to_data(
            variant,
            config=(
                f"--psm {psm} "
                "-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            ),
            output_type=pytesseract.Output.DICT, timeout=4,
        )
        pass_votes = []
        for text, confidence in zip(data["text"], data["conf"]):
            value = text.strip().upper()
            try:
                score = float(confidence)
            except (TypeError, ValueError):
                continue
            if len(value) == 1 and value.isalpha() and score >= min_confidence:
                votes.setdefault(value, []).append(score)
                pass_votes.append((value,score))
        strong_votes.append(pass_votes[0] if len(pass_votes) == 1 and pass_votes[0][1] >= 80 else None)
        if index == 1 and strong_votes[0] is not None and strong_votes[1] is not None:
            a,b = strong_votes[:2]
            if a[0] == b[0]:
                return a[0],max(a[1],b[1])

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
) -> list[tuple[str, float] | None] | None:
    """Read isolated wheel glyphs in one Tesseract process.

    One glyph is placed on each row of a contact sheet. The narrow uppercase I
    is recognized geometrically, while Tesseract reads the remaining glyphs
    together. Row positions retain successful reads even when a row fails;
    only that missing or ambiguous glyph needs individual voting.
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
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        _, threshold = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        if float(np.median(gray)) < 127:
            threshold = cv2.bitwise_not(threshold)
        foreground = cv2.findNonZero(255 - threshold)
        if foreground is None:
            continue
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
        return results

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
        output_type=pytesseract.Output.DICT, timeout=4,
    )
    # Each row has a known vertical extent. A missing/merged OCR token
    # cannot shift all later letters onto the wrong physical coordinates.
    readings = {}
    pitch = cell_height+gap
    for token,confidence,top in zip(data["text"],data["conf"],data["top"]):
        value = "".join(char for char in token.strip().upper() if char.isalpha())
        try:
            score,y = float(confidence),int(top)
        except (TypeError,ValueError):
            continue
        row = y//pitch
        if (0 <= row < len(pending) and 0 <= y-row*pitch < cell_height
                and len(value) == 1 and score >= min_confidence):
            readings.setdefault(row,[]).append((value,score))
    for row,(index,_) in enumerate(pending):
        found = readings.get(row,[])
        if len(found) == 1:
            results[index] = found[0]
    return results



def detect_wheel_letters(
    source: str | Path | np.ndarray,
    *,
    tesseract_cmd: str | None = None,
    cache: WheelReadCache | None = None,
    force_individual: bool = False,
    require_ring: bool = False,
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

    if force_individual:
        cache = None  # independent OCR on a new capture
    resolved_tesseract = resolve_tesseract_cmd(tesseract_cmd, required=True)
    pytesseract.pytesseract.tesseract_cmd = resolved_tesseract
    cache_key = cache.key(image,resolved_tesseract) if cache is not None else None
    if cache is not None:
        prior = cache.get(cache_key)
        if prior is not None and (not require_ring or valid_wheel_ring(
                [g.center for g in prior],image.shape)):
            return prior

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
    batch_cache = {}
    glyph_cache = {}
    centers = (preferred_center, 0.72 if preferred_center == 0.755 else 0.755, 0.79)
    for center_y_ratio in centers:
        # Banner-free layouts move the whole wheel down by roughly 7% of
        # screen height. Check this position when the usual scans are partial.
        if center_y_ratio == 0.79 and any(len(items) >= 5 for items in alternatives):
            break
        boxes = _letter_components(image, center_y_ratio=center_y_ratio)
        if require_ring and (len(boxes)<3 or (len(boxes)<=4 and not valid_wheel_ring(
                [(x+bw/2,y+bh/2) for x,y,bw,bh in boxes],image.shape))):
            continue  # scenery/single buttons cannot trigger glyph OCR
        # Identical components from overlapping vertical masks are the
        # very same pixels. OCR them once per frame.
        key = tuple(boxes)
        if key not in batch_cache:
            recognized_items = None if force_individual else _read_glyph_batch(image,boxes)
            if recognized_items is None or len(recognized_items) != len(boxes):
                recognized_items = [None]*len(boxes)
            else:
                recognized_items = list(recognized_items)
            for i,box in enumerate(boxes):
                recognized_items[i] = _correct_glyph_shape(image,box,recognized_items[i])
                if recognized_items[i] is None:
                    if box not in glyph_cache:
                        glyph_cache[box] = _read_single_glyph(image,box)
                    recognized_items[i] = _correct_glyph_shape(image,box,glyph_cache[box])
            batch_cache[key] = recognized_items
        recognized_items = batch_cache[key]
        letters: list[WheelLetter] = []
        for (x, y, box_width, box_height), recognized in zip(boxes, recognized_items):
            if recognized is None:
                continue
            letter, confidence = recognized
            letters.append(WheelLetter(
                letter, x, y, box_width, box_height, confidence
            ))
        letters.sort(key=lambda item: (item.center[1], item.center[0]))
        if not require_ring or valid_wheel_ring([g.center for g in letters],image.shape):
            alternatives.append(letters)

    if not alternatives:
        return []

    # Do not stop merely because the first vertical-center estimate finds
    # three valid glyphs. A five-letter wheel can be partially clipped by a
    # slightly misplaced ellipse, and the second estimate may recover the
    # missing outer letters. Compare both complete candidate sets.
    best = max(
        alternatives,
        key=lambda items: (
            len(items),
            sum(item.confidence or 0.0 for item in items),
        ),
    )
    if cache is not None:
        cache.put(cache_key,best)
    return best



# Native portrait reference points, clockwise from the top. Read actual
# glyph bounds inside each window so shuffled letters keep their identity.
_KEY_SLOTS = {
    5: ((359,1026),(503,1134),(448,1303),(273,1303),(219,1134)),
    6: ((361,955),(498,1039),(498,1199),(360,1279),(222,1199),(221,1039)),
    7: ((360,946),(492,1013),(525,1156),(434,1271),(286,1271),(196,1156),(227,1013)),
}


def _slot_boxes(image, count):
    if count not in _KEY_SLOTS or image.shape[:2] != (1561,720):
        return []
    slots = _KEY_SLOTS[count]
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    dark = _wheel_text_polarity(gray,.755 if count==5 else .72) == "dark"
    boxes = []
    for cx,cy in slots:
        patch = gray[cy-56:cy+56,cx-60:cx+60]
        mask = patch<55 if dark else patch>200
        stats = cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2][1:]
        candidates = [(int(x),int(y),int(w),int(h)) for x,y,w,h,area in stats
                      if 0<x and 0<y and x+w<120 and y+h<112 and area>300
                      and 55<=h<=95 and 8<=w<=112
                      and abs(x+w/2-60)<=12 and abs(y+h/2-56)<=12]
        if len(candidates)!=1:
            return []
        x,y,w,h = candidates[0]
        boxes.append((cx-60+x,cy-56+y,w,h))
    return boxes


def read_key_slots(image, count, cmd=None):
    """Return a complete candidate ring or defer to the general detector."""
    boxes = _slot_boxes(image,count)
    if not boxes:
        return []
    pytesseract.pytesseract.tesseract_cmd = resolve_tesseract_cmd(cmd,required=True)
    readings = _read_glyph_batch(image,boxes)
    if not readings or len(readings)!=count:
        return []
    wheel = []
    for box,reading in zip(boxes,readings):
        result = _correct_glyph_shape(image,box,reading)
        if result is None:
            result = _correct_glyph_shape(image,box,_read_single_glyph(image,box))
        if not result:
            return []
        wheel.append(WheelLetter(result[0],*box,result[1]))
    return wheel
