# Full catalog audit — levels 1–5000

The entire numbered catalog was checked, not just the early packs. The separate
CSV records the result for every level, distinct supporting source hosts,
the old and new answer counts, any individual additions/removal and alternate
sources with incomplete lists. All 5,000 levels are present, consisting of
4 live-verified detailed entries and 4,996 compact entries.

## Results (including the preceding 193–240 repair)

| Status | Levels |
|---|---:|
| Three published required-word lists agree with the unchanged catalog | 2,550 |
| Required words added after three matching published lists | 2,402 |
| Bonus word corrected to required word at 4490 | 1 |
| Different-wheel tutorial variants retained, including 4 live-verified entries | 47 |
| Total | 5,000 |

Compared to the original bank, 3,844 required-word occurrences were added and
one incorrectly classified bonus word was removed (54,798 to 58,641 answer
occurrences). Level 4490's HICK was explicitly classified as bonus by two of
the sources; KITE was listed as required by all three. The original 47
different-wheel entries (levels 4–50) are preserved, not confidently verified
against the alternate wheel. The four detailed entries have not changed.
The reference publications may share upstream data, so three matching sites
do not mean three independent in-game observations.

Five numbered levels (2004, 2008, 2063, 2573, 2877) also had an additional
published guide that omitted one word from the otherwise matching three
lists. Those partial sources are documented in the CSV. No union of conflicting
variants was made. The only remaining entry without a full-wheel required
answer, 4084, is legitimate: three references list only shorter required
answers; the seven-letter anagram REGATTA is bonus according to Wordscapes Cheat.

The five bulk Puzzle Game Master pages covering 1–5000 were used as screening
references, not authoritative regular-word lists, because they mix bonus words
with required words. The prior numerical metric comparison in the CSV is
historical and is not proof of the exact word list. All repaired compact rows
have null tile counts; previously recorded counts may describe incomplete
boards. Existing counts for unchanged rows are preserved. No board layouts,
artwork, or live-device behavior were changed.

## Reference publications

- https://wordscapes.yourdictionary.com/answers/sky/dusk/193/
- https://www.wordscapescheat.com/answers/sky/dusk/193
- https://braingames.net/wordscapes-answers-level/193/
- https://www.mywordgames.com/wordscapes-level-193/
- https://qunb.com/wordscapes-level-241-answers
- https://www.gameanswer.net/wordscapes-level-3105/
- https://www.wordcheats.com/wordscapes-answers/3105
- https://www.puzzlegamemaster.com/wordscapes-answers-all-levels/
- https://www.wordscapescheat.com/answers/tower/crag/4490
- https://www.wordscapescheat.com/answers/shore/sand/4084

The previous audit and its CSV remain available for comparison. The existing
reconciliation script remains conservative: it does not automatically remove
words or merge conflicting lists. Level 4490 was a reviewed, specific data
correction, not a new general deletion policy.

## Checks

Run from the repository root:

    py -m unittest discover -s tests -p "test_*catalog*audit.py" -v
    py -m unittest discover -s tests -p "test_catalog_reconciliation.py" -v

The Python runtime loader also loaded and indexed exactly 5,000 entries.
No live iPhone test was performed; the audit is a data repair, not a claim
that all puzzles will now complete without OCR or navigation failures.
