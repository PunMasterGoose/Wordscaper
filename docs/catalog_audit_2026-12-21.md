# Catalog audit — 2026-12-21

All numbered levels 1–5000 are present (4 detailed entries and 4,996 catalog
rows). The reconciliation check validated their word syntax, duplicate
answers, letter multiplicities, and any recorded tile-count bounds.

## Confirmed repairs

48 consecutive levels (193–240, Dusk, Cloud and Sun) were checked against
three separately published answer lists. All 48 had omissions; 77 required
words were added. All existing words were retained. Three-source agreement
does not prove these reference sites are independently authored; a future
live-board variant may differ. The user's screenshots corroborate the
omissions in levels 193 and 194.

Sources for the three-way comparison:
- https://wordscapes.yourdictionary.com/answers/sky/dusk/193/ (individual
  numbered pages for Dusk, Cloud and Sun)
- https://www.mywordgames.com/wordscapes-level-193/ (individual numbered pages)
- https://braingames.net/wordscapes-answers-level/193/ (individual numbered pages)
- https://www.wordscapescheat.com/answers/sky/cloud/211 (used for 211, 220 and
  224 instead of My Word Games; My Word Games included an inconsistent
  regular/bonus listing for 211 and the other two pages could not be read).
The per-level audit CSV records the actual source hosts used.

Previously counted rows can be incomplete. All 48 repaired rows now have
null tile counts, because the original counts may describe a different or
partial board. No new board geometry was inferred. Detailed hand-verified
entries and all other catalog rows are unchanged.

## Numeric reference cross-check

Compared all 5,000 levels against the CC BY 4.0 numerical metrics dataset:
Pop (2026), Wordscapes Level Metrics Dataset, version 1.0,
https://www.solvingwordscapes.com/wordscapes-level-dataset/
DOI: 10.5281/zenodo.23737776.
The source CSV mirror is
https://huggingface.co/datasets/PopKornmm/wordscapes-level-metrics.
Only derived count-comparison flags are stored here.

| Comparison | Levels |
|---|---:|
| Wheel length and word-length distribution match | 2,285 |
| Same wheel length, catalog has potential count deficits | 745 |
| Same wheel length, differing or excess counts | 748 |
| Different wheel length | 1,222 |

Count mismatches can reflect different numbered puzzle variants. They do not
establish which words are absent; notably the count metrics disagree with the
user's actual boards at 193 and 194. A matching count is not proof of exact
answers. 1,502 catalog entries still have no full-wheel word after repairs;
this is only a prioritization signal. All other 4,948 non-detailed levels
still need a word-list comparison before they can be marked verified.

## Repeatable reconciliation

Use three separately supplied, reviewed reference JSON files. Each file has
a source host or URL and entries of level + complete answer words. The
script requires exact three-source agreement, checks each word against
the wheel using repeated-letter counts, refuses to remove existing words,
and never changes hand-verified rows. Counts alone never supply answers.

Run the audit (no writes to catalog):

    py scripts/reconcile_answer_bank.py --reference first.json --reference second.json --reference third.json --metrics wordscapes-level-metrics-v1.csv

Add --apply only to apply agreed additions. The script writes a backup on
first change, updates the catalog atomically, and reports unresolved
disagreements. No automatic downloads are made, and no game artwork or
layouts are stored. The tests can run with stock Python:

    py -m unittest discover -s tests -p test_catalog_reconciliation.py -v
