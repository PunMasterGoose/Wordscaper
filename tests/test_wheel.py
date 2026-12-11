import shutil

import cv2
import numpy as np
import pytest

from wordscaper.vision.wheel import detect_wheel_letters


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
