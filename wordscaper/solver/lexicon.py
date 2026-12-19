from __future__ import annotations

from collections import Counter, defaultdict, OrderedDict
from itertools import combinations
from pathlib import Path
import re


_WORD_RE = re.compile(r"^[A-Z]+$")


class Lexicon:
    """Length-indexed dictionary with multiset filtering for a letter wheel."""

    def __init__(self, words: list[str]):
        cleaned = {
            word.strip().upper()
            for word in words
            if word and _WORD_RE.fullmatch(word.strip().upper())
        }
        self.words = frozenset(cleaned)
        grouped: dict[int, list[str]] = defaultdict(list)
        for word in cleaned:
            if len(word) >= 2:
                grouped[len(word)].append(word)
        self.by_length = {length: tuple(sorted(items)) for length, items in grouped.items()}
        # All solvers share the immutable dictionary. Cache by letter
        # multiset, not display order; callers still get a fresh list.
        self._candidate_cache = OrderedDict()
        self._anagrams = defaultdict(list)
        for n, items in self.by_length.items():
            if n <= 9 and len(items) >= 128:
                for word in items:
                    self._anagrams["".join(sorted(word))].append(word)

    @classmethod
    def from_file(cls, path: str | Path) -> "Lexicon":
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(
                f"Dictionary not found: {file_path}. Run `python scripts/get_dictionary.py` first."
            )
        return cls(file_path.read_text(encoding="utf-8").splitlines())

    def candidates(self, letters: str, length: int) -> list[str]:
        """Return only exact-length words buildable from the supplied multiset."""
        key = ("".join(sorted(letters.upper())), length)
        if key in self._candidate_cache:
            self._candidate_cache.move_to_end(key)
            return list(self._candidate_cache[key])
        pool = self.by_length.get(length, ())
        if len(pool) >= 128 and len(key[0]) <= 9 and length <= 9:
            # A seven-letter wheel has at most 35 distinct keys per length.
            keys = {"".join(part) for part in combinations(key[0], length)}
            result = tuple(sorted(word for part in keys for word in self._anagrams.get(part, ())))
        else:
            available = Counter(key[0])
            result = tuple(word for word in pool if not (Counter(word) - available))
        self._candidate_cache[key] = result
        if len(self._candidate_cache) > 256:
            self._candidate_cache.popitem(last=False)
        return list(result)

