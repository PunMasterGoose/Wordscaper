from __future__ import annotations

from collections import Counter, defaultdict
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
        available = Counter(letters.upper())
        return [
            word
            for word in self.by_length.get(length, ())
            if not (Counter(word) - available)
        ]
