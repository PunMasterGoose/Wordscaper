from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable


@dataclass(frozen=True, order=True)
class Cell:
    row: int
    col: int


@dataclass(frozen=True)
class Tile:
    cell: Cell
    x: int
    y: int
    width: int
    height: int
    filled: bool = False
    letter: str | None = None
    # Locally verified unfamiliar fill, scoped to this measured board.
    fill_rgb: tuple[int, int, int] | None = None

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.width // 2, self.y + self.height // 2)


@dataclass(frozen=True)
class WordSlot:
    slot_id: str
    direction: str  # "across" or "down"
    cells: tuple[Cell, ...]

    @property
    def length(self) -> int:
        return len(self.cells)


@dataclass
class GridLayout:
    rows: int
    cols: int
    tiles: dict[Cell, Tile]
    slots: list[WordSlot] = field(default_factory=list)

    @property
    def occupied_count(self) -> int:
        return len(self.tiles)

    def to_dict(self) -> dict:
        return {
            "rows": self.rows,
            "cols": self.cols,
            "occupied_cells": self.occupied_count,
            "tiles": [
                {
                    "row": cell.row,
                    "col": cell.col,
                    "x": tile.x,
                    "y": tile.y,
                    "width": tile.width,
                    "height": tile.height,
                    "filled": tile.filled,
                    "letter": tile.letter,
                }
                for cell, tile in sorted(self.tiles.items())
            ],
            "slots": [
                {
                    "id": slot.slot_id,
                    "direction": slot.direction,
                    "length": slot.length,
                    "cells": [[c.row, c.col] for c in slot.cells],
                }
                for slot in self.slots
            ],
        }


def build_slots(occupied: Iterable[Cell]) -> list[WordSlot]:
    """Build every contiguous across/down run of two or more occupied cells."""
    occupied_set = set(occupied)
    if not occupied_set:
        return []

    slots: list[WordSlot] = []
    max_row = max(c.row for c in occupied_set)
    max_col = max(c.col for c in occupied_set)

    for row in range(max_row + 1):
        run: list[Cell] = []
        run_number = 0
        for col in range(max_col + 2):
            cell = Cell(row, col)
            if cell in occupied_set:
                run.append(cell)
            else:
                if len(run) >= 2:
                    run_number += 1
                    slots.append(WordSlot(f"A{row + 1}.{run_number}", "across", tuple(run)))
                run = []

    for col in range(max_col + 1):
        run = []
        run_number = 0
        for row in range(max_row + 2):
            cell = Cell(row, col)
            if cell in occupied_set:
                run.append(cell)
            else:
                if len(run) >= 2:
                    run_number += 1
                    slots.append(WordSlot(f"D{col + 1}.{run_number}", "down", tuple(run)))
                run = []
    return slots
