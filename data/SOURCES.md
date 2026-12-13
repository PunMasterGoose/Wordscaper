# Dictionary source

The project does not commit a third-party word list. Fetch the ENABLE word list locally with:

```powershell
py scripts/get_dictionary.py
```

Source: [dolph/dictionary `enable1.txt`](https://github.com/dolph/dictionary/blob/master/enable1.txt), the ENABLE (Enhanced North American Benchmark Lexicon) list compiled by M. Cooper and Alan Beale. The ENABLE authors dedicated the master word list to the public domain and request attribution. The downloaded copy is stored locally as `data/enable1.txt` and is intentionally git-ignored.

The list is a broad English vocabulary, not Wordscapes' official acceptance dictionary. It may contain obscure or inflected words the game rejects, and may omit newer accepted words. The crossword intersections narrow the candidate set; acceptance compatibility can be improved later from manually confirmed results.

## Wordscapes puzzle answers

The initial verified puzzle-specific entry is Wordscapes Level 16, Pine 4:
[Wordscapes Level 16 Answers](https://wordscapesanswer.com/level-16/).

The reference lists wheel letters I T G H S and seven main answers:
HIT, ITS, SIT, HITS, SIGH, THIS, and SIGHT. The local answer-bank entry
also requires the observed board's seven slot lengths and the four already
filled words (HITS, ITS, SIGHT, THIS) before it can be selected. This is an
unofficial answer reference, not an official PeopleFun data source. The
answer bank is currently a small verified seed, not a complete level database.
