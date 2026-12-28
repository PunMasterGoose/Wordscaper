"""Speculative geometry only. Live board checks still select each word."""
from dataclasses import dataclass, field


@dataclass
class CatalogPaths:
    key: tuple = ()
    paths: dict = field(default_factory=dict)

    def prepare(self, level, wheel, words, build):
        # Exact centers and order matter, including duplicate letters.
        if not all(hasattr(g, "center") for g in wheel):
            self.paths.clear()
            self.key = ()
            return
        key = (level, tuple((g.letter, tuple(g.center)) for g in wheel), build)
        if self.key != key:
            self.paths.clear()
            self.key = key
        for word in words:
            if word in self.paths:
                continue
            try:
                self.paths[word] = build(word, wheel)
            except ValueError:
                # An unusable future word must not stop a valid current one.
                continue

    def take(self, word, wheel, build):
        if word not in self.paths:
            return build(word, wheel)
        path = self.paths[word]
        return path.copy() if isinstance(path, list) else path
