import cv2
import numpy as np
import pytest
import shutil

from PIL import Image

from wordscaper.vision.filled import read_filled_tile_letters
from wordscaper.models import Cell, GridLayout, Tile, build_slots
from wordscaper.device.runner import verify_slot_changed, wait_for_slot_confirmation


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


def synthetic_five_cell_slot():
    image = np.full((130, 510, 3), (70, 90, 88), dtype=np.uint8)
    tiles = {}
    for col in range(5):
        x, y, size = 8 + col * 100, 20, 88
        cv2.rectangle(image, (x, y), (x + size, y + size), (215, 230, 225), -1)
        cell = Cell(0, col)
        tiles[cell] = Tile(cell, x, y, size, size, filled=False)
    return image, GridLayout(1, 5, tiles, build_slots(tiles))


def test_swipe_verification_rejects_one_changed_cell_out_of_five():
    before, layout = synthetic_five_cell_slot()
    after = before.copy()
    tile = layout.tiles[Cell(0, 0)]
    cv2.rectangle(
        after,
        (tile.x, tile.y),
        (tile.x + tile.width, tile.y + tile.height),
        (18, 205, 20),
        -1,
    )
    result = verify_slot_changed(before, after, layout, layout.slots[0])
    assert result["changed_cells"] == 1
    assert result["required_cells"] == 3
    assert not result["accepted"]


def test_swipe_verification_accepts_majority_green_transition():
    before, layout = synthetic_five_cell_slot()
    after = before.copy()
    for col in range(4):
        tile = layout.tiles[Cell(0, col)]
        cv2.rectangle(
            after,
            (tile.x, tile.y),
            (tile.x + tile.width, tile.y + tile.height),
            (18, 205, 20),
            -1,
        )
    result = verify_slot_changed(before, after, layout, layout.slots[0])
    assert result["green_cells_changed"] == 4
    assert result["required_cells"] == 3
    assert result["accepted"]


def test_waits_for_delayed_green_tile_animation(monkeypatch):
    before_bgr, layout = synthetic_five_cell_slot()
    after_bgr = before_bgr.copy()
    for col in range(4):
        tile = layout.tiles[Cell(0, col)]
        cv2.rectangle(
            after_bgr,
            (tile.x, tile.y),
            (tile.x + tile.width, tile.y + tile.height),
            (18, 205, 20),
            -1,
        )

    def to_pil(image):
        return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    frames = [to_pil(before_bgr), to_pil(before_bgr), to_pil(after_bgr)]

    class FakeNative:
        def __init__(self):
            self.index = 0

        def capture_fresh(self, previous, timeout):
            self.index += 1
            return frames[self.index] if self.index < len(frames) else None

    latest, result = wait_for_slot_confirmation(
        FakeNative(),
        frames[0],
        before_bgr,
        layout,
        layout.slots[0],
        timeout=1.0,
        poll_interval=0.0,
    )

    assert result["accepted"]
    assert result["green_cells_changed"] == 4
    assert latest is frames[2]

