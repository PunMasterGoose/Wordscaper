# Wordscaper

[Wordscaper 2.0 perpetual iPhone mode and field test](WORDSCAPER_2.md)

[PhoneBot Lab setup and tests](PHONEBOT_LAB.md)

An offline, screenshot-driven Wordscapes crossword recognizer and dictionary constraint solver.

The core idea is deliberately database-free: detect the currently visible tile geometry, infer every across/down slot and its exact length, read the wheel letters (including duplicates), then search only dictionary words of the matching length that can be built from that letter multiset. Intersections are solved as a constraint-satisfaction problem.

## Current scope (v0.1)

- Detects a changing crossword shape from occupied tile positions; no fixed level template.
- Reconstructs pale empty cells, saturated-green completed cells, and cells whose tile edges are partially obscured by bonus icons.
- Merges tile candidates across brightness thresholds, uses median lattice spacing, and recovers a missing leftmost column or completed green rows above the pale cells.
- Reads white letters from completed green cells and dark revealed letters from pale cells, then uses both as fixed constraints at crossword intersections.
- Wheel OCR evaluates vertically shifted wheel positions, isolates the letter ring from surrounding controls, and handles narrow uppercase I glyphs separately.
- Infers across/down word slots and exact slot lengths.
- Segments each letter-wheel glyph separately, preserving duplicate letters; supports both white-on-dark and dark-on-pale wheel themes.
- Filters words by exact length and available letter counts.
- Uses crossword intersections, arc consistency and minimum-remaining-values backtracking to find consistent fills.
- Reports OCR coordinates and a JSON result for diagnostics.

This release is an offline puzzle-analysis tool. It does not tap, swipe, inject into, or otherwise automate the live game. That keeps the solver independent of the game client and avoids relying on unsupported game automation.

## Windows setup

1. Install Python 3.10 or newer.
2. Install Tesseract OCR for Windows. The easiest route is:

```powershell
winget install --id UB-Mannheim.TesseractOCR -e
```

   Wordscaper automatically checks `PATH` and the standard Windows install folders.
   If you installed Tesseract somewhere custom, pass its full path with `--tesseract-cmd`.
3. Open PowerShell in this folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py scripts/get_dictionary.py
```

## Analyze a screenshot

```powershell
py -m wordscaper.cli analyze .\level.png --dictionary .\data\enable1.txt
```

Machine-readable output and a visual detection overlay:

```powershell
py -m wordscaper.cli analyze .\level.png --dictionary .\data\enable1.txt --json --debug-image .\diagnostics\level-overlay.png
```

If Tesseract is installed but not on PATH:

```powershell
py -m wordscaper.cli analyze .\level.png --tesseract-cmd "C:\Program Files\Tesseract-OCR\tesseract.exe"
```

## Solver model

For each detected slot of length `N`, the lexicon returns only words where:

- `len(word) == N`
- the word's letter multiset is a subset of the wheel's letter multiset

For example, wheel `ALLW` yields four-letter candidates such as `WALL` and three-letter candidates such as `ALL` and `LAW`; a candidate needing two Ws is rejected. Crossing cells then constrain the candidate domains until a consistent fill is found.

## Wordscapes answer bank

A small, signature-matched answer bank lives at `data/wordscapes_answers.json`.
It currently includes a verified Pine 4 / Level 16 entry. A match requires the
wheel letters, the complete set of slot lengths, and several already-filled
words to agree; matching the wheel alone is deliberately insufficient.

When a known entry matches, the solver restricts candidates to that puzzle's
main answers. It also treats answers as distinct across slots. During play, a
word shared by every remaining valid solution can be submitted even if its
exact slot assignment is ambiguous; visual verification checks every slot that
word could occupy. The answer bank is a growing seed, not yet a complete
database of all Wordscapes levels.

## Dictionary notes

The default download is ENABLE, a broad public-domain English word list. It is not the game's official dictionary, so dictionary membership is a candidate, not a guarantee that the game accepts the word. See [`data/SOURCES.md`](data/SOURCES.md).

## Development

```powershell
py -m pytest
```

The test suite includes synthetic puzzles with different grid dimensions, repeated wheel letters, dictionary multiplicity checks, crossing constraints, and an end-to-end screenshot pipeline.


## Native iPhone mode (USB)

Wordscaper can connect directly to an iPhone over USB using the same PyMobileDevice3
iOS 27+ userspace tunnel, HEVC screen stream and Indigo digitizer input used by the user's
Word Search Explorer setup. AirDroid and BLE are not used.

### One-time Windows setup

1. Install Python 3.10 or newer.
2. Install Tesseract OCR for Windows:

```powershell
winget install --id UB-Mannheim.TesseractOCR -e
```

   Wordscaper automatically checks `PATH` and the standard Windows install folders.
3. Install project and native dependencies:

```powershell
py -m pip install -r requirements.txt
py -m pip install -r requirements-native.txt
```

4. Connect the iPhone with a data-capable USB cable, unlock it, and tap **Trust This Computer** if prompted.
5. Enable Developer Mode on the iPhone. If the developer disk image is not mounted yet, run:

```powershell
py -m pymobiledevice3 usbmux list
py -m pymobiledevice3 mounter auto-mount
```

6. Download the offline dictionary:

```powershell
py scripts/get_dictionary.py
```

### AutoLaunch (optional)

AutoLaunch is the first integration of the reusable `phonebotcore` startup
package. It uses the existing **Phone Network** DNS service, then opens the
installed Wordscapes app through the already paired native device connection.

One-time setup: verify Phone Network is configured for your iPhone, with working
phone DNS and **Start DNS with puzzle bots** enabled in its dashboard. If the
dashboard points to an older checkout, enable this setting again from the
updated checkout. AutoLaunch will explicitly turn filtering on if it was paused
or off, check the registered listener, launch Wordscapes without killing any
existing game process, and wait for positive game-screen evidence.

To start playing perpetually:

```powershell
py -m wordscaper.cli ios --autolaunch --autostart --max-words 0
```

To open the game but wait for F12:

```powershell
py -m wordscaper.cli ios --autolaunch --standby --max-words 0
```

`--autolaunch` alone uses standby; `--autostart` and `--standby` also imply it.
Without these flags, the existing manual workflow is unchanged. F12 pauses or
resumes play and Esc exits. Autostart is consumed once; a deliberate pause
does not trigger another automatic start. An active perpetual AutoLaunch run
reopens and rechecks the game after reconnecting, while a paused bot does not
pull it to the foreground on reconnect. Unknown/unsupported launch or screen
states fall back to manual F12 standby, never an automatic touch.

A failed or missing Phone Network registration blocks AutoLaunch. Explicit
`--no-phone-network` permits launching without its DNS check, only if your phone
has working DNS independently. No DNS, VPN, firewall, or pairing settings are
changed on the phone. The DNS check is from the PC; verify iPhone query counters
in Phone Network. The shared listener stays on after a bot exits.

Future bots can reuse `phonebotcore.GameTarget`, `phonebotcore.AutoLaunch`,
`phonebotcore.launch_game`, `phonebotcore.wait_for_game`, and
`phonebotcore.network.preflight`, setting their own bundle ID and providing
a game-specific positive-screen recognizer. The package is included in this
repository; cross-project packaging and live app-launch testing remain a next
step. No OS service or permanent sign-in launch is installed.

### Start Wordscaper

Open Wordscapes on the iPhone and leave it on a normal unsolved puzzle. Keep the phone
unlocked and upright in portrait. Close any other native iPhone mirror or Word Search
Explorer native session first, then run:

```powershell
py -m wordscaper.cli ios --dictionary data/enable1.txt --max-words 1
```

For the exact Level 5 screenshot used in the initial tests, a tiny smoke-test word list
is included, so the first USB/touch check can run without downloading the full dictionary:

```powershell
py -m wordscaper.cli ios --dictionary data/level5-smoke-test.txt --max-words 1
```

That three-word list is only for the Level 5 ALLW puzzle; use ENABLE for other levels.

If more than one paired iPhone is connected, specify its UDID with `--udid YOUR_DEVICE_UDID`.
The console waits for **F12**. F12 starts or pauses solving; **Esc** stops the session.
A pause or stop during a gesture always sends a touch-release event. Wordscaper captures
the live screen, detects the current crossword and wheel, solves only exact-length words
that fit the wheel's letter multiset, then swipes each unambiguous word through the wheel.

After each swipe, the first implementation checks for a persistent visual change in the
corresponding crossword tiles. It stops if the result cannot be confirmed rather than
blindly continuing. Screenshots and verification reports are written to `diagnostics/`.

For slow navigation, open `diagnostics/navigation_live.png` while the bot is
still running. It is saved before recognition begins (rate-limited during
animation polling), so there is no need to wait for a failed scan.
`diagnostics/navigation_timing.json` identifies the current detector, whether
it is still running, recent elapsed times, and navigation OCR launches/cache
hits. The screenshot and timing file are replaced atomically; close a Windows
viewer if it prevents replacement. Navigation caches exact OCR input for up
to 15 seconds, not tap coordinates or approximate screen matches; actions
still require current-frame verification.

The user advances to the next level manually and presses F12 again. Automatic next-level
navigation is not part of this first live test.

### First-run troubleshooting

- `usbmux list` should show the paired iPhone. If it does not, check the Apple USB device
  driver and the Trust This Computer prompt.
- If Developer Mode or the developer disk image is unavailable, native screen streaming
  will not start. Follow the iPhone's on-device Developer Mode prompt and retry.
- The native video server uses a free loopback port automatically on each connection.
  To require a particular port, pass `--port 8766`. If it is occupied, close
  its owner or use `--port 0`. Close any other native iPhone mirroring session
  before connecting to the same phone.
- If the crossword is not recognized, inspect `diagnostics/current.png` and
  `diagnostics/grid_failure.png`. The latter now shows both bright-tile and
  dark-tile threshold masks for the live screen.
- If a word was already accepted before Wordscaper started, green filled cells
  are included in the crossword geometry. Their white letters are OCR-read and
  used as fixed crossing constraints; fully filled words are not swiped again.
- Wheel recognition supports both dark letters on a pale translucent wheel and
  bright letters on a dark wheel. It isolates glyphs inside the wheel area and
  filters low-confidence background artifacts.
- Grid detection supports Wordscapes' pale translucent crossword tiles over
  textured backgrounds, while retaining the earlier dark-tile fallback.
- A dictionary word is only a candidate. The game may reject uncommon words that ENABLE
  contains; unconfirmed swipes pause the solver.

Use of gameplay automation may be restricted by the game's publisher terms. This project
is an experimental local tool; use it at your own discretion.


### First-letter swipe reliability

Native wheel swipes hold the initial touch for 140 ms and send an explicit position event before moving to the second glyph. This prevents the first letter from being skipped and a remaining suffix from being accepted as a bonus word.


### Popup controls

The iOS runner checks for English dismissal controls at board entry, during
the results transition, and after an unconfirmed swipe in unlimited mode.
It compares two frames before tapping and stops if a control persists. A
standalone X requires a recognized panel heading. Contextual actions such
as OK need a matching message. The numbered results screen has its own
handler. Unknown screens may still require manual intervention.

The rules in `data/popup_controls.json` are candidate labels and context
restrictions. The references identify observed examples. Other labels are
heuristics. OCR can miss text or mistake an unrelated control for a match.
Stay in Wordscapes while the runner is active and use Esc to stop.

Generate synthetic examples with Pillow 10.1+ using
`py scripts/popup_dataset.py diagnostics/popup_dataset`. The output contains
generic mock screens, pixel annotations and YOLO labels. Negative examples
have empty label files. The detector uses OCR and contrast checks directly.
It does not require a model download or training.

### Offline answer catalog and perpetual play

The catalog covers numbered levels 1–5000. Run continuously with:

```powershell
py -m wordscaper.cli ios --dictionary data/enable1.txt --max-words 0
```

F12 pauses/resumes; Esc exits. Existing hand-verified entries and measured
catalog tile counts are retained. Newly sourced rows may have a null tile
count: those rows provide answer words, not evidence for repairing grid
geometry. Exact level + wheel matches still require fresh visual confirmation
for each word. An independent full crossword match requires every slot and
crossing to agree. Actual game variants, removed words and optional words can
vary; the live board and bounded recovery remain authoritative.

Source notes: individual tile counts and wheel letters are from
[Wordscapes Answer](https://wordscapesanswer.com/). Word-list-only rows use
[Puzzle Game Master's public level lists](https://www.puzzlegamemaster.com/wordscapes-answers-all-levels/),
with wheel multiplicities and word-length counts checked against the
[Pop / SolvingWordscapes level metrics dataset](https://www.solvingwordscapes.com/wordscapes-level-dataset/)
(CC BY 4.0). Only factual answer words and numeric identifiers/counts are stored;
no game artwork or grid layouts are copied. Individual reference variants may
still differ from your version of the game.

To fetch any missing rows or refresh a specific word-list-only range with
individual published pages, stop the bot first, then use:

```powershell
py scripts/import_answer_bank.py --from-level 2017 --through 5000 --verify-counts
```

This is optional and may take a while. The importer rate-limits public page
requests, rejects invalid wheel multiplicities, checkpoints progress, and
never replaces an existing counted or hand-verified entry. A direct
per-level lookup and a wheel index keep catalog lookup times independent of
total database size. Swipe hold times and confirmation requirements are unchanged.
