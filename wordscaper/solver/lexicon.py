from __future__ import annotations

from collections import Counter, defaultdict, OrderedDict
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
        available = Counter(key[0])
        result = tuple(word for word in self.by_length.get(length, ())
                       if not (Counter(word) - available))
        self._candidate_cache[key] = result
        if len(self._candidate_cache) > 256:
            self._candidate_cache.popitem(last=False)
        return list(result)

