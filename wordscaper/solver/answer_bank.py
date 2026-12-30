from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from functools import lru_cache

from wordscaper.models import GridLayout
from wordscaper.solver.csp import solve_crossword
from wordscaper.solver.lexicon import Lexicon


def completed_slot_words(layout: GridLayout) -> set[str]:
    """Return words whose every tile is already green and has a recognized letter."""
    completed = set()
    for slot in layout.slots:
        tiles = [layout.tiles[cell] for cell in slot.cells]
        if tiles and all(tile.filled and tile.letter for tile in tiles):
            completed.add("".join(tile.letter for tile in tiles).upper())
    return completed


def wheel_key(letters):
    return "".join(sorted(str(letters).upper()))


class IndexedAnswerBank(list):
    """Read-only catalog snapshot with indexed wheels, levels and vocabulary.

    The loader caches the snapshot by file timestamp/size. Keep normal list
    iteration and concatenation for diagnostics/tests, but do not mutate it.
    """

    def __init__(self, entries):
        super().__init__(entries)
        by_wheel, by_level = defaultdict(list), defaultdict(list)
        for entry in self:
            by_wheel[wheel_key(entry.get("wheel", ""))].append(entry)
            by_level[entry.get("level")].append(entry)
        self.by_wheel = {w: tuple(items) for w, items in by_wheel.items()}
        self.by_level = {n: tuple(items) for n, items in by_level.items()}
        self.frequencies = Counter(w.upper() for e in self for w in e.get("answers", ()))
        self.vocabulary = Lexicon(list(self.frequencies))

    def _immutable(self, *args, **kwargs):
        raise TypeError("Answer bank is a read-only snapshot")

    __setitem__ = __delitem__ = __iadd__ = __imul__ = _immutable
    append = extend = insert = pop = clear = remove = reverse = sort = _immutable


def entries_for_wheel(entries, letters):
    key = wheel_key(letters)
    if isinstance(entries, IndexedAnswerBank):
        return entries.by_wheel.get(key, ())
    return tuple(e for e in entries if wheel_key(e.get("wheel", "")) == key)


def entries_for_level(entries, level):
    if isinstance(entries, IndexedAnswerBank):
        return entries.by_level.get(level, ())
    return tuple(e for e in entries if e.get("level") == level)


def catalog_frequencies(entries, letters=None):
    """Count answer occurrences, optionally restricting to a usable wheel."""
    if isinstance(entries, IndexedAnswerBank):
        if letters is None:
            return entries.frequencies.copy()
        return Counter({word: entries.frequencies[word]
                        for n in range(2, len(letters)+1)
                        for word in entries.vocabulary.candidates(letters, n)})
    available = Counter(letters.upper()) if letters is not None else None
    return Counter(w.upper() for e in entries for w in e.get("answers", ())
                   if available is None or not (Counter(w.upper()) - available))


def load_answer_bank(path: str | Path | None) -> list[dict]:
    if path is None:
        return []
    file_path = Path(path)
    if not file_path.exists():
        return []
    stat = file_path.stat()
    return _read_bank(file_path.resolve(), stat.st_mtime_ns, stat.st_size)


# Additional answers from iPhone Lab sessions. Match only the short legacy
# catalog rows. Updated catalogs and user-authored puzzle records take priority.
# The old tile count describes the shorter board, so discard it unless measured.
_IOS_ADDITIONS = {
    (410, "AHLLRT", 25, 10): (None, "HALT THRALL"),
    (411, "BBINOR", 31, 13): (None, "RIBBON"),
    (412, "EIKNRS", 43, 14): (None, "RINSE SINKER"),
    (413, "ABBERR", 32, 13): (None, "BARBER"),
    (414, "AGGHSY", 29, 12): (None, "GASH SHAGGY"),
    (415, "CDEEFT", 20, 7): (None, "DEFECT"),
    (416, "DEEGRV", 33, 11): (None, "VERGED"),
    (417, "DIMOPU", 23, 9): (None, "DIP PODIUM"),
    (418, "DGIRTU", 32, 13): (None, "TURGID"),
    (419, "GINPPU", 21, 9): (None, "GUN UPPING"),
    (420, "CEIKRT", 26, 8): (None, "TICKER TRIKE"),
    (421, "ALLOSW", 29, 11): (None, "SALLOW"),
    (422, "ADENPX", 36, 15): (None, "EXPAND"),
    (423, "BDNOOY", 15, 6): (None, "BOND NOBODY"),
    (424, "CEIOPS", 38, 11): (None, "COPIES"),
    (425, "DEHRSW", 24, 9): (None, "SHREW SHREWD"),
    (426, "DGHOOT", 32, 13): (None, "HOTDOG"),
    (427, "EEHINR", 19, 7): (None, "HEREIN"),
    (428, "BELOSU", 35, 13): (None, "BLOUSE LOBE"),
    (429, "ACLLMY", 23, 7): (None, "CALMLY"),
    (430, "ABEFLL", 41, 14): (45, "BEFALL"),
    (431, "DEEFLL", 23, 8): (None, "FELLED"),
    (432, "AILLPR", 36, 15): (None, "PAIR PILLAR"),
    (433, "ADINPU", 26, 12): (None, "UNPAID"),
    (434, "ACLORU", 34, 12): (None, "OCULAR"),
    (435, "EFFLRU", 16, 6): (None, "LURE RUFFLE"),
    (436, "ADEHLS", 52, 18): (None, "LASHED"),
    (437, "BBGRUY", 27, 10): (None, "GRUBBY"),
    (438, "EEFLRY", 32, 13): (None, "FLYER FREELY LEERY"),
    (439, "CDEKOO", 21, 6): (None, "COKE COOKED"),
    (440, "EHIKRS", 43, 13): (None, "SHRIEK"),
    (441, "BDHIRY", 17, 6): (23, "DRY HYBRID"),
    (442, "CEIORT", 43, 16): (None, "EROTIC"),
    (443, "AELSYZ", 24, 10): (28, "SLEAZY"),
    (444, "ABCEHL", 35, 11): (None, "BLEACH CABLE"),
    (445, "AFNNOT", 24, 11): (None, "NONFAT"),
    (446, "DDEEGR", 25, 8): (33, "DREDGE GREED"),
    (447, "IKNNSY", 21, 9): (None, "SKIN SKINNY"),
    (448, "EFILLT", 54, 19): (None, "FILLET"),
    (449, "ABDDEE", 22, 9): (26, "BEADED"),
    (450, "CEEPRY", 24, 9): (33, "CREPE CREEPY"),
    (451, "CDEKTU", 26, 9): (33, "DECK TUCKED"),
    (452, "BDEGIR", 45, 16): (57, "BRIDGE DIRGE RIDGE"),
    (453, "AEKMPU", 21, 8): (24, "MAKEUP"),
    (454, "DEEPSY", 23, 7): (31, "SEEDY SPEEDY"),
    (455, "ABSUWY", 27, 12): (35, "SUBWAY SWAY"),
    (456, "AGIRST", 47, 19): (51, "GRATIS"),
    (457, "DEGGJO", 16, 7): (20, "JOGGED"),
    (458, "HNORTW", 48, 18): (55, "THROWN WORTH"),
    (459, "PRSUYY", 18, 7): (26, "SPUR SYRUPY"),
    (460, "DEILPS", 53, 18): (60, "DISPEL PILED"),
    (461, "DEEFLX", 22, 8): (26, "FLEXED"),
    (462, "DEIKPS", 35, 11): (39, "SPIKED"),
    (463, "CIMSTY", 21, 7): (24, "MYSTIC"),
    (464, "DENPRU", 54, 19): (57, "UNDER"),
    (465, "GLNSUY", 29, 11): (36, "SLUG SNUGLY"),
    (466, "CEFNOR", 45, 17): (50, "CONFER"),
    (467, "EFGLNU", 34, 11): (37, "ENGULF"),
    (468, "OPSSTU", 46, 15): (54, "POST TOSSUP"),
    (469, "ADEEHL", 28, 9): (32, "HEALED"),
    (470, "ELNOOS", 33, 10): (None, "LOOSEN NOOSE SOON"),
    (471, "ACFLNO", 33, 11): (37, "FALCON"),
    (472, "AEGLRV", 57, 19): (61, "GRAVEL"),
    (473, "EIMOPS", 24, 7): (27, "IMPOSE"),
    (474, "ABDEIS", 45, 17): (57, "ASIDE BASED BIASED"),
    (475, "ENNORU", 19, 7): (23, "NEURON"),
    (476, "AEIKNT", 51, 19): (55, "NEAT"),
    (477, "EILSWY", 16, 6): (24, "SLEW WISELY"),
    (478, "CEIKLS", 30, 10): (None, "LICE SILK SICKLE"),
    (479, "EGHHIT", 20, 7): (30, "EIGHTH HEIGHT"),
    (480, "EHIMRT", 60, 18): (64, "MIRTH"),
    (481, "DEEEKR", 12, 4): (19, "REED REEKED"),
    (482, "AEEHLR", 39, 14): (None, "HEALER"),
    (485, "CDEIKK", 17, 6): (21, "KICKED"),
    (486, "BDELMMU", 20, 5): (28, "DUEL MUMBLE"),
    (531, "CHLOSU", 15, 4): (None, "OUCH SLOUCH"),
    (532, "CORRSUY", 39, 12): (None, "SCURRY CURSOR"),
    (533, "DEEHMT", 24, 8): (None, "THEMED"),
    (534, "EELMRY", 25, 9): (None, "MERELY LEERY"),
    (535, "CEKORT", 28, 10): (None, "ROCKET"),
    (536, "BDEILL", 38, 14): (None, "BILLED"),
    (537, "DEEERV", 17, 6): (None, "VEERED"),
    (538, "EFGGIOR", 29, 8): (33, "FORGE"),
    (594, "BELLTU", 30, 11): (None, "BELT BULLET"),
    (613, "INOOPS", 31, 12): (None, "POISON"),
    (618, "CCEEINS", 31, 8): (None, "SCENIC SIN"),
}


@lru_cache(maxsize=4)
def _read_bank(file_path, modified, size):
    """Cache the parsed catalog until a pull changes its timestamp or size."""
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    puzzles = payload.get("puzzles", [])
    if not isinstance(puzzles, list):
        raise ValueError(f"Invalid Wordscapes answer bank: {file_path}")
    entries = [item for item in puzzles if isinstance(item, dict)]
    for level, pack, wheel, count, words in payload.get("catalog", []):
        answers = words.split()
        correction = _IOS_ADDITIONS.get((level, wheel, count, len(answers)))
        if correction and set(answers).isdisjoint(correction[1].split()):
            count, extra = correction
            answers.extend(extra.split())
        entries.append({
            "id": f"catalog-{level}-{wheel.lower()}",
            "level": level, "pack": pack, "wheel": wheel,
            "tile_count": count, "answers": answers,
            "slot_lengths": sorted(map(len, answers)),
            "source": (f"https://wordscapesanswer.com/level-{level}/" if count is not None
                       else f"https://www.puzzlegamemaster.com/wordscapes-answers-level-{(level-1)//1000*1000+1}/"),
            "catalog": True,
        })
    return IndexedAnswerBank(entries)


def near_catalog_entry(entries, letters, layout, level=None):
    """Identify a unique catalog board without demanding perfect grid OCR.

    When a level number is unavailable, the wheel must identify one catalog
    entry globally, and the visible tile/slot counts must independently agree.
    This is a hint for verified recovery, never proof of a completed word.
    """
    wheel = "".join(sorted(letters.upper()))
    matches = [entry for entry in entries_for_wheel(entries, wheel)
               if entry.get("catalog")
               and (level is None or entry.get("level") == level)]
    if len(matches) != 1:
        return None
    entry = matches[0]
    if (entry.get("tile_count") is None
            or abs(layout.occupied_count - entry["tile_count"]) > 2
            or abs(len(layout.slots) - len(entry["answers"])) > 1):
        return None
    if level is None:
        if not completed_slot_words(layout) <= set(entry["answers"]):
            return None
        observed = Counter(slot.length for slot in layout.slots)
        expected = Counter(map(len, entry["answers"]))
        if sum((observed-expected).values()) + sum((expected-observed).values()) > 4:
            return None
    return entry


def _match_payload(puzzle: dict, answers: list[str], remaining: list[str]) -> dict:
    return {
        "id": puzzle.get("id"),
        "level": puzzle.get("level"),
        "pack": puzzle.get("pack"),
        "source": puzzle.get("source"),
        "catalog": puzzle.get("catalog", False),
        "wheel": str(puzzle.get("wheel", "")).upper(),
        "answers": [str(word).upper() for word in answers],
        "remaining_answers": [str(word).upper() for word in remaining],
        "required_filled_words": sorted(
            str(word).upper() for word in puzzle.get("required_filled_words", [])
        ),
    }


def match_answer_bank(
    layout: GridLayout,
    letters: str,
    path: str | Path | None,
) -> dict | None:
    """Match a known puzzle by its full signature or an explicit progression signature.

    Full-board matches require wheel, all slot lengths, and several completed
    words. A progression signature is an exact, pre-recorded partial board
    shape and letter pattern, allowing recovery after the game removes solved
    words from the visible crossword.
    """
    wheel = "".join(sorted(letters.upper()))
    slot_lengths = sorted(slot.length for slot in layout.slots)
    filled_words = completed_slot_words(layout)
    observed_patterns = {
        slot.slot_id: "".join(layout.tiles[cell].letter or "_" for cell in slot.cells)
        for slot in layout.slots
    }
    matches = []
    alternatives = []

    for puzzle in entries_for_wheel(load_answer_bank(path), wheel):
        answers = [str(word).upper() for word in puzzle.get("answers", [])]
        if not answers:
            continue

        if puzzle.get("catalog"):
            # Numbers can be misread and level orders vary across versions.
            # Require a complete assignment using every listed answer once.
            # Bulk answer references without a published occupied count may
            # guide strict full-board solving, but never infer missing/extra
            # tiles or become a near match based on an invented count.
            count = puzzle.get("tile_count")
            if (puzzle["slot_lengths"] != slot_lengths
                    or (count is not None and count != layout.occupied_count)
                    or (count is None and {c for slot in layout.slots for c in slot.cells} != set(layout.tiles))
                    or not filled_words <= set(answers)):
                continue
            trial = solve_crossword(layout, wheel, Lexicon(answers), max_solutions=1)
            if trial.solutions and Counter(trial.solutions[0].values()) == Counter(answers):
                alternatives.append((0, puzzle, answers, answers))
            continue

        if sorted(puzzle.get("slot_lengths", [])) == slot_lengths:
            required = {str(word).upper() for word in puzzle.get("required_filled_words", [])}
            expected_cells = puzzle.get("occupied_cells")
            if expected_cells is not None and {
                tuple(cell) for cell in expected_cells
            } != {(cell.row, cell.col) for cell in layout.tiles}:
                # A shifted scan can preserve the crossword despite different
                # coordinates. Prove every crossing against the live slots.
                if (len(expected_cells) == layout.occupied_count
                        and len(answers) == len(layout.slots)
                        and len(filled_words) >= 2
                        and required <= filled_words <= set(answers)):
                    trial = solve_crossword(layout, wheel, Lexicon(answers), max_solutions=2)
                    if (not trial.truncated and len(trial.solutions) == 1
                            and Counter(trial.solutions[0].values()) == Counter(answers)):
                        alternatives.append((0, puzzle, answers, answers))
                continue
            exact_start = (puzzle.get("match_empty_layout") and expected_cells
                           and filled_words <= set(answers))
            if (required and required.issubset(filled_words)) or exact_start:
                matches.append((len(required), puzzle, answers, answers))
                continue

        for signature in puzzle.get("progress_signatures", []):
            expected_patterns = {
                str(slot_id): str(pattern).upper()
                for slot_id, pattern in signature.get("slot_patterns", {}).items()
            }
            if not expected_patterns or observed_patterns != expected_patterns:
                continue
            expected_count = signature.get("tile_count")
            if expected_count is not None and layout.occupied_count != int(expected_count):
                continue
            remaining = [
                str(word).upper()
                for word in signature.get("remaining_answers", [])
            ]
            if not remaining or not set(remaining).issubset(answers):
                continue
            # Prefer exact partial signatures with more observed fixed letters.
            fixed_count = sum(len(pattern) - pattern.count("_") for pattern in expected_patterns.values())
            matches.append((100 + fixed_count, puzzle, answers, remaining))

    if not matches:
        matches = alternatives
    if not matches:
        return None
    matches.sort(key=lambda item: item[0], reverse=True)
    best_score = matches[0][0]
    best = [item for item in matches if item[0] == best_score]
    answer_sets = {
        (tuple(sorted(item[2])), tuple(sorted(item[3])))
        for item in best
    }
    if len(answer_sets) != 1:
        return None
    _, puzzle, answers, remaining = best[0]
    payload = _match_payload(puzzle, answers, remaining)
    # Repeated puzzles exist at different level numbers. The words can be
    # proved by the board, but the number cannot; don't predict the wrong
    # next level solely from an otherwise identical answer set.
    levels = {item[1].get("level") for item in best}
    if len(levels) > 1:
        payload["level"] = None
        payload["pack"] = None
        payload["possible_levels"] = sorted(n for n in levels if isinstance(n,int))
    return payload

