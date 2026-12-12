import cv2
import numpy as np
import pytest
import shutil

from wordscaper.vision.filled import read_filled_tile_letters
from wordscaper.models import Cell, GridLayout, Tile, build_slots


def synthetic_green_word():
    image = np.zeros((600, 400, 3), dtype=np.uint8)
    image[:] = (70, 90, 88)
    occupied = {Cell(row, 0) for row in range(4)}
    letters = ["L", "U", "S", "H"]
    tiles = {}
    for row, letter in enumerate(letters):
        x, y, size = 150, 80 + row * 105, 92
        cv2.rectangle(image, (x, y), (x + size, y + size), (18, 205, 20), -1)
        cv2.putText(
            image, letter, (x + 16, y + 70),
            cv2.FONT_HERSHEY_SIMPLEX, 2.2, (250, 250, 250), 6, cv2.LINE_AA,
        )
        cell = Cell(row, 0)
        tiles[cell] = Tile(cell, x, y, size, size, filled=True)
    return image, GridLayout(4, 1, tiles, build_slots(occupied))


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract is required for OCR test")
def test_reads_letters_from_green_prefilled_cells():
    image, layout = synthetic_green_word()
    result = read_filled_tile_letters(image, layout)
    assert [result.tiles[Cell(row, 0)].letter for row in range(4)] == ["L", "U", "S", "H"]
