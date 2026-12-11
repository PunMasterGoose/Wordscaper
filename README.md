# Wordscaper

An offline, screenshot-driven Wordscapes crossword recognizer and dictionary constraint solver.

The core idea is deliberately database-free: detect the currently visible tile geometry, infer every across/down slot and its exact length, read the wheel letters (including duplicates), then search only dictionary words of the matching length that can be built from that letter multiset. Intersections are solved as a constraint-satisfaction problem.

## Current scope (v0.1)

- Detects a changing crossword shape from occupied tile positions; no fixed level template.
- Infers across/down word slots and exact slot lengths.
- Segments each letter-wheel glyph separately, preserving duplicate letters.
- Filters words by exact length and available letter counts.
- Uses crossword intersections, arc consistency and minimum-remaining-values backtracking to find consistent fills.
- Reports OCR coordinates and a JSON result for diagnostics.

This release is an offline puzzle-analysis tool. It does not tap, swipe, inject into, or otherwise automate the live game. That keeps the solver independent of the game client and avoids relying on unsupported game automation.

## Windows setup

1. Install Python 3.10 or newer.
2. Install Tesseract OCR for Windows and make sure `tesseract.exe` is on `PATH`. If it is not, pass its full path with `--tesseract-cmd`.
3. Open PowerShell in this folder:

```powershell
py -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
py -m pip install -r requirements.txt
py scripts/get_dictionary.py
```

## Analyze a screenshot

```powershell
py -m wordscaper.cli analyze .\\level.png --dictionary .\\data\\enable1.txt
```

Machine-readable output and a visual detection overlay:

```powershell
py -m wordscaper.cli analyze .\\level.png --dictionary .\\data\\enable1.txt --json --debug-image .\\diagnostics\\level-overlay.png
```

If Tesseract is installed but not on PATH:

```powershell
py -m wordscaper.cli analyze .\\level.png --tesseract-cmd "C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
```

## Solver model

For each detected slot of length `N`, the lexicon returns only words where:

- `len(word) == N`
- the word's letter multiset is a subset of the wheel's letter multiset

For example, wheel `ALLW` yields four-letter candidates such as `WALL` and three-letter candidates such as `ALL` and `LAW`; a candidate needing two Ws is rejected. Crossing cells then constrain the candidate domains until a consistent fill is found.

## Dictionary notes

The default download is ENABLE, a broad public-domain English word list. It is not the game's official dictionary, so dictionary membership is a candidate, not a guarantee that the game accepts the word. See [`data/SOURCES.md`](data/SOURCES.md).

## Development

```powershell
py -m pytest
```

The test suite includes synthetic puzzles with different grid dimensions, repeated wheel letters, dictionary multiplicity checks, crossing constraints, and an end-to-end screenshot pipeline.
