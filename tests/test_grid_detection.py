import cv2
import numpy as np

from wordscaper.vision.grid import detect_grid


def synthetic_screenshot():
    height, width = 1536, 709
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        shade = int(105 + 35 * y / height)
        image[y, :] = (shade, shade + 2, shade + 5)
    xs = [91, 226, 360, 495]
    ys = [295, 430, 565]
    occupied = [(1, 0), (1, 1), (1, 2), (1, 3), (0, 1), (0, 3), (2, 1), (2, 3)]
    for row, col in occupied:
        x, y = xs[col], ys[row]
        cv2.rectangle(image, (x, y), (x + 124, y + 124), (62, 61, 66), -1, cv2.LINE_AA)
        cv2.rectangle(image, (x, y), (x + 124, y + 124), (48, 47, 52), 3, cv2.LINE_AA)
    return image


def test_detects_dynamic_grid_and_word_lengths():
    layout = detect_grid(synthetic_screenshot())
    assert (layout.rows, layout.cols, layout.occupied_count) == (3, 4, 8)
    assert sorted(slot.length for slot in layout.slots) == [3, 3, 4]


def test_different_grid_dimensions_are_inferred_without_a_level_template():
    height, width = 1536, 709
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        shade = int(105 + 35 * y / height)
        image[y, :] = (shade, shade + 2, shade + 5)
    xs = [72, 182, 292, 402, 512]
    ys = [260, 370, 480, 590]
    occupied = {
        (0, 2),
        (1, 0), (1, 1), (1, 2), (1, 3), (1, 4),
        (2, 0), (2, 2), (2, 4),
        (3, 2),
    }
    for row, col in occupied:
        x, y = xs[col], ys[row]
        cv2.rectangle(image, (x, y), (x + 99, y + 99), (62, 61, 66), -1, cv2.LINE_AA)
    layout = detect_grid(image)
    assert (layout.rows, layout.cols, layout.occupied_count) == (4, 5, 10)
    assert sorted(slot.length for slot in layout.slots) == [2, 2, 4, 5]

 

def test_keeps_empty_columns_as_real_crossword_gaps():
    height, width = 1536, 709
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        shade = int(105 + 35 * y / height)
        image[y, :] = (shade, shade + 2, shade + 5)
    # Entire middle column is empty. The two vertical words must not be joined.
    for x in (150, 420):
        for y in (295, 430, 565):
            cv2.rectangle(image, (x, y), (x + 124, y + 124), (62, 61, 66), -1, cv2.LINE_AA)
    layout = detect_grid(image)
    assert (layout.rows, layout.cols, layout.occupied_count) == (3, 3, 6)
    assert sorted(slot.length for slot in layout.slots) == [3, 3]
    assert {slot.direction for slot in layout.slots} == {"down"}
