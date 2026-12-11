import cv2
import numpy as np

from wordscaper.vision.analyze import analyze_screenshot


def make_level_five_reference(path):
    height, width = 1536, 709
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        shade = int(105 + 35 * y / height)
        image[y, :] = (shade, shade + 2, shade + 5)

    # The same 3x4 occupied-cell pattern as the user's Level 5 reference.
    xs = [91, 226, 360, 495]
    ys = [295, 430, 565]
    occupied = [(1, 0), (1, 1), (1, 2), (1, 3), (0, 1), (0, 3), (2, 1), (2, 3)]
    for row, col in occupied:
        x, y = xs[col], ys[row]
        cv2.rectangle(image, (x, y), (x + 124, y + 124), (62, 61, 66), -1, cv2.LINE_AA)

    # Wheel letters are rendered separately so the OCR path is tested too.
    cv2.circle(image, (355, 1100), 220, (35, 35, 35), -1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for letter, origin in [("L", (325, 980)), ("A", (160, 1140)), ("W", (440, 1140)), ("L", (325, 1300))]:
        cv2.putText(image, letter, origin, font, 3.2, (255, 255, 255), 10, cv2.LINE_AA)

    cv2.putText(image, "LEVEL 5", (285, 150), font, 1.1, (255, 255, 255), 3, cv2.LINE_AA)
    assert cv2.imwrite(str(path), image)


def test_full_screenshot_pipeline(tmp_path):
    screenshot = tmp_path / "synthetic-level-5.png"
    dictionary = tmp_path / "words.txt"
    make_level_five_reference(screenshot)
    dictionary.write_text("ALL\nLAW\nWALL\n", encoding="utf-8")

    result = analyze_screenshot(screenshot, dictionary)
    assert result["letters"] == "ALLW"
    assert result["grid"]["occupied_cells"] == 8
    assert sorted(slot["length"] for slot in result["grid"]["slots"]) == [3, 3, 4]
    assert result["solutions"] == [{"A2.1": "WALL", "D2.1": "LAW", "D4.1": "ALL"}]
