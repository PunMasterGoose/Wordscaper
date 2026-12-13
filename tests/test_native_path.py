from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from wordscaper.device.native_ios import NativeIOS
from wordscaper.device.runner import (
    build_wheel_path,
    unresolved_slot_patterns,
    verify_any_slot_changed,
    verify_slot_changed,
)
from wordscaper.models import Cell, GridLayout, Tile, WordSlot, build_slots


def make_wheel(items):
    return [SimpleNamespace(letter=letter, center=center) for letter, center in items]


def test_duplicate_letters_use_distinct_wheel_positions():
    wheel = make_wheel([
        ("L", (360, 950)), ("A", (205, 1100)),
        ("W", (500, 1100)), ("L", (360, 1250)),
    ])
    path = build_wheel_path("ALL", wheel)
    assert len(path) == 3
    assert len(set(path)) == 3
    assert path[0] == (205, 1100)
    assert set(path[1:]) == {(360, 950), (360, 1250)}


def test_wheel_path_rejects_unavailable_letters():
    wheel = make_wheel([("A", (10, 10)), ("L", (20, 20))])
    try:
        build_wheel_path("CAT", wheel)
    except ValueError as exc:
        assert "cannot be formed" in str(exc)
    else:
        raise AssertionError("Expected unavailable-letter rejection")


def test_native_swipe_always_releases_touch():
    class RecordingNative(NativeIOS):
        def __init__(self):
            self.events = []
            self.start_event, self.move_event, self.end_event = 0, 1, 2

        def send(self, point, event):
            self.events.append((point, event))

    native = RecordingNative()
    frame = Image.new("RGB", (720, 1560))
    native.swipe_points(frame, [(100, 100), (200, 200), (300, 100)],
                        guard=lambda: None, duration=0.01)
    assert native.events[0] == ((100 / 720, 100 / 1560), 0)
    assert native.events[-1] == ((300 / 720, 100 / 1560), 2)
    assert all(event == 1 for _, event in native.events[1:-1])


def test_swipe_releases_when_interrupted():
    class RecordingNative(NativeIOS):
        def __init__(self):
            self.events = []
            self.start_event, self.move_event, self.end_event = 0, 1, 2

        def send(self, point, event):
            self.events.append((point, event))

    native = RecordingNative()
    count = 0

    def guard():
        nonlocal count
        count += 1
        if count == 3:
            raise KeyboardInterrupt

    try:
        native.swipe_points(Image.new("RGB", (100, 200)), [(10, 10), (80, 80)],
                            guard=guard, duration=0.01)
    except KeyboardInterrupt:
        pass
    assert native.events[0][1] == 0
    assert native.events[-1][1] == 2


def test_tile_change_verification_accepts_persistent_fill():
    before = np.full((220, 220, 3), 20, dtype=np.uint8)
    after = before.copy()
    cv2.rectangle(after, (35, 35), (185, 185), (230, 230, 230), -1)
    cell = Cell(0, 0)
    layout = GridLayout(1, 1, {cell: Tile(cell, 30, 30, 160, 160)}, [])
    slot = WordSlot("A1.1", "across", (cell,))
    assert verify_slot_changed(before, after, layout, slot)["accepted"]


def test_tile_change_verification_rejects_unchanged_frame():
    before = np.full((220, 220, 3), 20, dtype=np.uint8)
    cell = Cell(0, 0)
    layout = GridLayout(1, 1, {cell: Tile(cell, 30, 30, 160, 160)}, [])
    slot = WordSlot("A1.1", "across", (cell,))
    assert not verify_slot_changed(before, before.copy(), layout, slot)["accepted"]

def test_unresolved_entries_are_not_treated_as_completed():
    occupied = {
        Cell(0, 0), Cell(0, 1),
        Cell(1, 0), Cell(2, 0),
        Cell(0, 3), Cell(1, 3), Cell(2, 3), Cell(3, 3),
    }
    filled_letters = {
        Cell(0, 1): "I",
        Cell(0, 3): "S",
    }
    tiles = {
        cell: Tile(
            cell, cell.col * 100, cell.row * 100, 90, 90,
            filled=cell in filled_letters,
            letter=filled_letters.get(cell),
        )
        for cell in occupied
    }
    layout = GridLayout(4, 4, tiles, build_slots(occupied))

    unresolved = unresolved_slot_patterns(layout)

    assert unresolved == {
        "A1.1": "_I",
        "D1.1": "___",
        "D4.1": "S___",
    }
    assert unresolved_slot_patterns(layout, {"A1.1"}) == {
        "D1.1": "___",
        "D4.1": "S___",
    }

def test_grid_shrink_confirms_word_removed_from_board(monkeypatch):
    occupied = {
        Cell(2, 1), Cell(2, 2), Cell(2, 3),
        Cell(1, 2), Cell(3, 2),
    }
    tiles = {
        cell: Tile(
            cell, cell.col * 100, cell.row * 100, 90, 90,
            filled=cell == Cell(2, 2),
            letter="I" if cell == Cell(2, 2) else None,
        )
        for cell in occupied
    }
    before_layout = GridLayout(4, 4, tiles, build_slots(occupied))
    across = next(slot for slot in before_layout.slots if slot.slot_id == "A3.1")
    down = next(slot for slot in before_layout.slots if slot.slot_id == "D3.1")

    remaining_cells = {Cell(1, 2), Cell(2, 2), Cell(3, 2)}
    after_tiles = {
        cell: tiles[cell] for cell in remaining_cells
    }
    after_layout = GridLayout(4, 3, after_tiles, build_slots(remaining_cells))

    import wordscaper.device.runner as runner
    monkeypatch.setattr(runner, "detect_grid", lambda image: after_layout)

    frame = np.full((500, 500, 3), 30, dtype=np.uint8)
    result = verify_any_slot_changed(
        frame, frame.copy(), before_layout, [across, down]
    )

    assert result["accepted"]
    assert result["mode"] == "grid-shrink"
    assert result["matched_slot_ids"] == ["A3.1"]
    assert result["checks"]["A3.1"]["grid_tiles_before"] == 5
    assert result["checks"]["A3.1"]["grid_tiles_after"] == 3
