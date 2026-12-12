import shutil

import cv2
import numpy as np
import pytest

from wordscaper.vision.wheel import detect_wheel_letters, _letter_components, _read_single_glyph


def synthetic_wheel():
    height, width = 1560, 720
    image = np.full((height, width, 3), 180, dtype=np.uint8)
    cv2.circle(image, (360, 1100), 220, (35, 35, 35), -1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for letter, origin in [("L", (330, 980)), ("A", (165, 1140)), ("W", (440, 1140)), ("L", (330, 1300))]:
        cv2.putText(image, letter, origin, font, 3.2, (255, 255, 255), 10, cv2.LINE_AA)
    return image


def test_letter_wheel_keeps_duplicate_letters():
    if not shutil.which("tesseract"):
        pytest.skip("Tesseract executable is not installed.")
    letters = detect_wheel_letters(synthetic_wheel())
    assert sorted(item.letter for item in letters) == ["A", "L", "L", "W"]


def synthetic_pale_wheel_with_dark_letters():
    height, width = 1561, 720
    yy, xx = np.mgrid[0:height, 0:width]
    rng = np.random.default_rng(7)
    noise = rng.normal(0, 8, (height, width))
    blue = 35 + 18 * np.sin(xx / 45) + 8 * np.cos(yy / 38) + noise * 0.35
    green = 85 + 38 * np.sin(xx / 57) + 22 * np.cos(yy / 71) + noise
    red = 28 + 20 * np.sin((xx + yy) / 75) + noise * 0.45
    image = np.stack((blue, green, red), axis=2).clip(0, 255).astype(np.uint8)

    # Wordscapes' alternate theme: dark letters over a pale translucent wheel.
    overlay = image.copy()
    cv2.circle(overlay, (360, 1180), 220, (215, 225, 218), -1, cv2.LINE_AA)
    image = cv2.addWeighted(overlay, 0.82, image, 0.18, 0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for letter, origin in [
        ("H", (328, 1065)),
        ("L", (190, 1175)),
        ("B", (476, 1175)),
        ("S", (419, 1343)),
        ("U", (233, 1345)),
    ]:
        cv2.putText(image, letter, origin, font, 3.2, (8, 8, 8), 10, cv2.LINE_AA)
    return image


def test_letter_wheel_reads_dark_letters_on_pale_translucent_wheel():
    if not shutil.which("tesseract"):
        pytest.skip("Tesseract executable is not installed.")
    letters = detect_wheel_letters(synthetic_pale_wheel_with_dark_letters())
    assert sorted(item.letter for item in letters) == ["B", "H", "L", "S", "U"]
    assert min(item.confidence for item in letters if item.confidence is not None) >= 35


def synthetic_forest_wheel_with_narrow_i():
    height, width = 1561, 720
    yy, xx = np.mgrid[0:height, 0:width]
    noise = np.random.default_rng(19).normal(0, 6, (height, width))
    image = np.stack((
        40 + 12 * np.sin(xx / 47) + noise,
        85 + 20 * np.sin(yy / 61) + noise,
        42 + 10 * np.cos((xx + yy) / 73) + noise,
    ), axis=2).clip(0, 255).astype(np.uint8)
    overlay = image.copy()
    cv2.circle(overlay, (360, 1124), 220, (220, 230, 222), -1, cv2.LINE_AA)
    image = cv2.addWeighted(overlay, 0.82, image, 0.18, 0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for letter, origin in [
        ("I", (350, 990)),
        ("T", (184, 1095)),
        ("S", (475, 1095)),
        ("G", (232, 1260)),
        ("H", (420, 1260)),
    ]:
        cv2.putText(image, letter, origin, font, 3.0, (5, 5, 5), 10, cv2.LINE_AA)
    # A center dot and a gift-like control sit outside the actual letter ring.
    cv2.circle(image, (360, 1170), 18, (110, 110, 110), -1, cv2.LINE_AA)
    cv2.rectangle(image, (590, 1240), (680, 1325), (15, 20, 220), -1)
    return image


def test_forest_wheel_reads_its_five_letters_without_rim_artifacts():
    if not shutil.which("tesseract"):
        pytest.skip("Tesseract executable is not installed.")
    image = synthetic_forest_wheel_with_narrow_i()
    letters = detect_wheel_letters(image)
    boxes_72 = _letter_components(image, center_y_ratio=0.72)
    reads_72 = [(box, _read_single_glyph(image, box)) for box in boxes_72]
    boxes_755 = _letter_components(image, center_y_ratio=0.755)
    reads_755 = [(box, _read_single_glyph(image, box)) for box in boxes_755]
    assert sorted(item.letter for item in letters) == ["G", "H", "I", "S", "T"], (
        f"letters={letters}; 0.72={reads_72}; 0.755={reads_755}"
    )

