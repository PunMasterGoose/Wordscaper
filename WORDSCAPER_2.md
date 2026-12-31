# Wordscaper 2.0 field test

Use the existing Windows Lab checkout and Python environment with the installed
dictionary, Tesseract and native iPhone dependencies. Enable **Start DNS with
puzzle bots** in Phone Network and unlock the connected iPhone. Double-click
`Start_Wordscaper_2.bat`. It opens Wordscapes, records a Lab session and waits
for F12. Once the console says `F12 listener active`, press F12 once.
The request stays queued through USB setup and game verification. If verification
fails, open the game manually and press F12 again. F12 toggles play and Esc exits. To start automatically after verified
launch, run `py -m wordscaper.cli ios --autostart --answer-list --max-words 0 --record-session`.

Open `diagnostics/wordscaper/live.html` locally in a browser. It refreshes every
two seconds. The rate uses elapsed wall time including pauses and startup.
Clears count distinct result levels or advancement to a verified successive
board. In answer-list mode the dashboard shows pending words.

## Answer-list mode

The batch launcher selects `--answer-list`. On a numbered level the bot
checks the wheel against the full answer key, including repeated letters.
At 720 × 1561 it first reads the known five-, six- or seven-letter positions.
Other layouts and failed slot reads use the regular wheel detector. The bot
builds all paths before touching the wheel, then checks for a fresh, unchanged
wheel and a close button before each swipe. F12 pauses and Esc exits.

Every numbered pass uses the same swipe speed and catalog order. The bot
releases each gesture without reading the word bubble or retracing a path.
Submitted means attempted. Five seconds after the last swipe, the full key
starts again if the same wheel is still present. Background animations do
not restart the timer. A changed wheel or popup interrupts the loop for
normal screen recognition. No crossword or tile color checks are needed.

After 30 seconds of inactivity, answer-list mode discards cached wheel
coordinates and rescans. If a home button conflicts with the tracked level,
the bot requires a catalog entry and three distinct home frames with the
same number and stable button position before tapping. After the transition,
it replaces the stale tracker without crediting skipped levels. The new
wheel still has to match the answer key before swiping.

The dashboard and console report swipe rate, recovery swipe rate and average
CPU cores used by the bot process in roughly one-minute windows. CPU excludes
separate OCR processes. A paused interval can lower the next reported rate.

Start from home for reliable identification. When a countdown hides the
number, a unique wheel or a recent local board with the same letters can
supply the key. If several levels share the letters, pass the current level
explicitly, for example `Start_Wordscaper_2.bat --level 618`. The live wheel
must still match. Word Drop uses a separate list because it has no numbered key.
The bot confirms both entrance labels, checks the live words-left counter
and wheel, then tries dictionary words with catalog words first. A matching
preview is still required. Numbered play resumes from the next level button.

## Previous controller without the answer-list flag

Run `py -m wordscaper.cli ios --standby --max-words 0 --record-session`
to use the following crossword-based workflow.

- The normal route checks the numbered level, the complete live ring including
  duplicates, and an unambiguous catalog answer set. Every swipe needs another
  matching frame. Crossword reconstruction is optional on that route.
- A mismatch triggers an independent heading and wheel check. The first pass
  continues with untried answers. Up to three uncertain words receive a more
  deliberate second attempt. Remaining work goes to crossing analysis and
  the existing last-word recovery. Queue submissions never prove a fill.
- AutoLaunch can recognize the Wordscapes title and bottom menu icons even
  when the level number is hidden. The same check helps classify diagnostic
  images. Recognition alone never opens a level. If the outline is damaged,
  the bot can look for a complete centered LEVEL label inside the home screen.
  A fresh frame, stable bounds and the expected label gate home taps.
  Three ineffective contacts allow one retry after reconnect. If that fails,
  monitoring waits for a different recognized screen or manual F12 control.
- At 5, 10, 20, 30 and 45 seconds of stalled progress, the existing watchdog
  progressively refreshes observations, wheel evidence, contacts and solver
  state. Exhausted routes can advance the local reset. Starting at 60 seconds,
  the watchdog checks whether video frames are advancing. Slow recognition
  alone no longer forces repeated USB resets at 60 and 90 seconds.
  At 120 seconds a launch-enabled session may reopen the game without killing
  it if the current numbered puzzle is recognized before and after reconnect.
  At 180 seconds the session monitors passively. Two fresh
  agreeing observations permit one reassessment per recognized screen until
  progress. Time thresholds run between operations. F12 pauses stay manual.
- The local SQLite event log in `diagnostics/wordscaper/levels.sqlite3`
  records queue paths, attempts, preview outcomes, measured catalog layouts
  when available, confirmations, elapsed time and recovery history. Repeated
  mismatches favor a slower start. Historical coordinates never authorize
  inputs. Automatic reconnects retain in-memory word evidence. A new process
  checks the live board again. Close the bot before deleting local history.
  Lab recordings are separate and can contain private screenshots.

### Recovering a partially solved level

A watchdog reset or automatic reconnect preserves the active answer record
and discards stale paths, images used for gestures and native frame IDs.
Restoring the queue requires the live level or a matching prior board, an
uncached complete wheel, the same answer set and a newer stable frame before
a swipe. Confirmed answers and matching previews keep their separate meanings.
A matched preview does not prove a fill. If the queue is exhausted, uncertain
words can use the remaining retry budget before crossing analysis takes over.

Popup OCR reads the full frame and the contrast crop concurrently. A failed
read blocks the generic popup tap. Successful results are reusable for up to
90 seconds only for byte-identical TSV requests with the same OCR options.

## Recording and optional reports

One launcher invocation creates a single rolling recording under
`lab-runs/ios-sessions`. Native reconnects append stream markers in that
recording. Exit with Esc to finalize the ZIP. The existing frame count and
128 MiB image budget apply across all reconnects. Earlier folders are untouched.

To publish the summary and failure diagnostics to a folder you already sync, create a
dedicated folder and set the following variable in PowerShell with its real path.
Restart the launcher after setting it.

```powershell
[Environment]::SetEnvironmentVariable("WORDSCAPER_REPORT_DIR", "G:\My Drive\Wordscaper", "User")
```

The summary is off by default. It replaces `Wordscaper-latest.txt` about every
30 seconds during play and on stalls or shutdown. It includes level, word
attempts, unresolved answers, recovery and performance metrics. It excludes
screenshots, console logs and device identifiers. Folder synchronization and
access permissions are managed separately. Remove the setting by replacing
the path with `$null`. Restart PowerShell for changed settings to take effect.

### Failure evidence

With the report folder configured, perpetual 2.0 play automatically writes
up to three rotating `Wordscaper-failure-1.txt` through
`Wordscaper-failure-3.txt` files and up to three cropped JPEGs. Each text file
contains JSON. Use the timestamp to find the newest incident, and only pair it
with the image named in its `image` field. Check `image_sha256` if synchronization
may still be in progress. A slot can contain an older JPEG when the new report
has no image.

Check `image_source` before interpreting a screenshot. An `incident` image
shows the failure itself. If the incident frame cannot be recognized, the
worker may recheck the previous board for this level and save it instead.
Such a report says `previous verified board`, sets `incident_frame_withheld`
and includes `previous_board_time`. This historical image does not establish
what blocked play. If neither frame passes recognition, only text is written.

The first eligible watchdog stage is 20 seconds. A preview mismatch, conflicting
board, blocked entrance, startup recognition failure, exception or reconnect can
also trigger a report. Reports include the last 100 structured events, word
attempts, frame timing and available OCR and solver evidence. Raw console text,
traceback messages and ZIPs stay local. An independent worker limits image
attempts to one per 30 seconds and skips excess requests when busy. It uses
the existing frame and never sends input. An image is saved only on positive
game recognition and omits the top 13% and bottom 6%. Recognition and cropping
cannot guarantee that overlays are absent. Use a private destination.

To keep logs without new screenshots, set `WORDSCAPER_FAILURE_IMAGES` to
`0`. To return to the original summary alone, set `WORDSCAPER_FAILURE_REPORTS`
to `0`. For example, to disable pictures for one run in PowerShell, use

```powershell
$env:WORDSCAPER_FAILURE_IMAGES = "0"
.\Start_Wordscaper_2.bat
```

Changing these settings leaves previously synced files in place.

## Validation and rollback

Use the existing Lab test environment. Put the Dec 29 stall ZIPs and the four original ZIPs for the
410, 511, 531 and 538 regressions in a local directory outside the repository.
From PowerShell run the following with your recording directory substituted.

```powershell
$env:WORDSCAPER_REPLAYS = "D:\LabArchives"
$env:WORDSCAPER_410_ZIP = Join-Path $env:WORDSCAPER_REPLAYS "ios_20261228_213806_116741.zip"
$env:WORDSCAPER_STALL_ZIPS = $env:WORDSCAPER_REPLAYS
py -m pytest tests -q
```

The replay tests read selected frames offline. They cannot establish device
delivery or live throughput. For the first field run, aim for 50 consecutive
ordinary levels without a manual restart, repeated blind taps or a false
completion. Keep the final ZIP and dashboard counts if the run stalls. Compare
time per clear and time lost to recovery before increasing speed.

Use `Start_Wordscaper_2.bat --legacy-play` to disable the supervisor. For the
original implementation including the old OCR behavior, switch back to
`feature/phonebot-lab` after stopping the bot.
