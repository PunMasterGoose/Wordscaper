from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace

from wordscaper.models import Cell, GridLayout, WordSlot
from wordscaper.solver.lexicon import Lexicon


@dataclass
class SolveResult:
    candidates: dict[str, list[str]]
    solutions: list[dict[str, str]]
    contradictions: list[str]
    truncated: bool = False


def _intersections(slots: list[WordSlot]) -> dict[tuple[str, str], list[tuple[int, int]]]:
    by_cell: dict[tuple[int, int], list[tuple[str, int]]] = defaultdict(list)
    for slot in slots:
        for index, cell in enumerate(slot.cells):
            by_cell[(cell.row, cell.col)].append((slot.slot_id, index))
    links: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for occupants in by_cell.values():
        for i, (slot_a, index_a) in enumerate(occupants):
            for slot_b, index_b in occupants[i + 1 :]:
                links[(slot_a, slot_b)].append((index_a, index_b))
                links[(slot_b, slot_a)].append((index_b, index_a))
    return links


def solve_crossword(
    layout: GridLayout,
    letters: str,
    lexicon: Lexicon,
    *,
    max_solutions: int = 25,
) -> SolveResult:
    """Solve all detected slots with exact-length, wheel-multiset candidates.

    Candidate domains are pruned by crossing letters (arc consistency), then
    backtracking chooses the slot with the fewest remaining candidates.
    """
    slots = layout.slots
    domains = {}
    wheel_inventory = Counter(letters.upper())
    for slot in slots:
        fixed = [
            (index, layout.tiles[cell].letter)
            for index, cell in enumerate(slot.cells)
            if layout.tiles[cell].letter
        ]
        # Wordscapes requires swiping the entire word, including letters
        # already present at crossword crossings. Fixed cells constrain the
        # spelling but never grant extra letters to the wheel inventory.
        candidates = [
            word
            for word in lexicon.by_length.get(slot.length, ())
            if all(word[index] == letter for index, letter in fixed)
            and not (Counter(word) - wheel_inventory)
        ]
        domains[slot.slot_id] = candidates
    initial = {key: list(value) for key, value in domains.items()}
    slot_lengths = {slot.slot_id: slot.length for slot in slots}
    contradictions = [
        f"{slot_id}: no {slot_lengths[slot_id]}-letter words fit {letters.upper()}"
        for slot_id, values in domains.items()
        if not values
    ]
    if contradictions:
        return SolveResult(initial, [], contradictions)

    links = _intersections(slots)
    slot_by_id = {slot.slot_id: slot for slot in slots}

    def propagate(state: dict[str, list[str]]) -> bool:
        changed = True
        while changed:
            changed = False

            # A crossword answer list contains distinct entries. Once a slot is
            # fixed to a word, remove that word from every other slot's domain.
            singleton_words = [
                values[0] for values in state.values() if len(values) == 1
            ]
            if len(singleton_words) != len(set(singleton_words)):
                return False
            fixed_words = set(singleton_words)
            for slot_id, domain in state.items():
                if len(domain) <= 1:
                    continue
                allowed = [word for word in domain if word not in fixed_words]
                if not allowed:
                    return False
                if len(allowed) != len(domain):
                    state[slot_id] = allowed
                    changed = True

            for (left_id, right_id), pairs in links.items():
                left_domain = state[left_id]
                right_domain = state[right_id]
                allowed_left = [
                    left_word
                    for left_word in left_domain
                    if any(
                        all(left_word[left_i] == right_word[right_i] for left_i, right_i in pairs)
                        for right_word in right_domain
                    )
                ]
                if not allowed_left:
                    return False
                if len(allowed_left) != len(left_domain):
                    state[left_id] = allowed_left
                    changed = True
        return True

    solutions: list[dict[str, str]] = []
    search_truncated = False

    def search(state: dict[str, list[str]]) -> None:
        nonlocal search_truncated
        if len(solutions) >= max_solutions:
            search_truncated = True
            return
        if not propagate(state):
            return
        unresolved = [slot_id for slot_id, values in state.items() if len(values) > 1]
        if not unresolved:
            solutions.append({slot_id: values[0] for slot_id, values in state.items()})
            return
        # Minimum Remaining Values: branch on the most constrained slot.
        choice = min(unresolved, key=lambda slot_id: (len(state[slot_id]), -len(slot_by_id[slot_id].cells)))
        for candidate in state[choice]:
            if len(solutions) >= max_solutions:
                search_truncated = True
                return
            next_state = {key: list(values) for key, values in state.items()}
            next_state[choice] = [candidate]
            search(next_state)

    search({key: list(value) for key, value in domains.items()})
    if not solutions:
        contradictions.append("No combination of dictionary words satisfies all crossword intersections.")
    return SolveResult(initial, solutions, contradictions, search_truncated)


def solve_with_ocr_recovery(
    layout: GridLayout,
    letters: str,
    lexicon: Lexicon,
    *,
    max_solutions: int = 25,
) -> tuple[SolveResult, list[dict]]:
    """Repair impossible fixed glyphs only when every complete fill agrees.

    Keep all wheel multiplicities, crossings and other OCR letters intact.
    Never repair a letter based on a capped search or an ambiguous result.
    The original layout is preserved if recovery cannot be proved.
    """
    original = solve_crossword(layout, letters, lexicon, max_solutions=max_solutions)
    if original.solutions:
        return original, []

    inventory = set(letters.upper())
    suspect = {
        cell: tile for cell, tile in layout.tiles.items()
        if tile.letter and tile.letter.upper() not in inventory
    }
    if not suspect:
        return original, []

    trial = replace(layout, tiles=dict(layout.tiles))
    for cell, tile in suspect.items():
        trial.tiles[cell] = replace(tile, letter=None)

    recovered = solve_crossword(trial, letters, lexicon, max_solutions=max_solutions)
    if not recovered.solutions or recovered.truncated:
        return original, []

    changes = []
    for cell, tile in sorted(suspect.items()):
        supported = {
            solution[slot.slot_id][index]
            for solution in recovered.solutions
            for slot in trial.slots
            for index, member in enumerate(slot.cells)
            if member == cell
        }
        if len(supported) != 1:
            return original, []
        letter = supported.pop()
        changes.append({
            "row": cell.row, "col": cell.col,
            "before": tile.letter, "after": letter,
        })
    for change in changes:
        cell = Cell(change["row"], change["col"])
        layout.tiles[cell] = replace(layout.tiles[cell], letter=change["after"])
    return recovered, changes
