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


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract is required for OCR test")
def test_reads_revealed_black_i_and_completed_green_word_this():
    image = np.full((420, 430, 3), (75, 100, 95), dtype=np.uint8)
    tiles = {}
    words = ["T", "H", "I", "S"]
    for col, letter in enumerate(words):
        x, y, size = 20 + col * 90, 65, 80
        cv2.rectangle(image, (x, y), (x + size, y + size), (18, 205, 20), -1)
        cv2.putText(
            image, letter, (x + 15, y + 62),
            cv2.FONT_HERSHEY_SIMPLEX, 2.0, (250, 250, 250), 5, cv2.LINE_AA,
        )
        cell = Cell(0, col)
        tiles[cell] = Tile(cell, x, y, size, size, filled=True)

    # A revealed letter on a pale tile is fixed, but the tile is not completed.
    x, y, size = 20, 190, 80
    cv2.rectangle(image, (x, y), (x + size, y + size), (220, 230, 225), -1)
    cv2.putText(
        image, "I", (x + 34, y + 62),
        cv2.FONT_HERSHEY_SIMPLEX, 2.0, (5, 5, 5), 5, cv2.LINE_AA,
    )
    cell = Cell(1, 0)
    tiles[cell] = Tile(cell, x, y, size, size, filled=False)

    layout = GridLayout(2, 4, tiles, build_slots(tiles))
    result = read_filled_tile_letters(image, layout)
    assert [result.tiles[Cell(0, col)].letter for col in range(4)] == ["T", "H", "I", "S"]
    assert result.tiles[Cell(1, 0)].letter == "I"
    assert not result.tiles[Cell(1, 0)].filled

