# Wordscaper 2.0 field test

Use the existing Windows Lab checkout and Python environment with the installed
dictionary, Tesseract and native iPhone dependencies. Enable **Start DNS with
puzzle bots** in Phone Network and unlock the connected iPhone. Double-click
`Start_Wordscaper_2.bat`. It opens Wordscapes, records a Lab session and waits
for F12. F12 toggles play and Esc exits. To start automatically after verified
launch, run `py -m wordscaper.cli ios --autostart --max-words 0 --record-session`.

Open `diagnostics/wordscaper/live.html` locally in a browser. It refreshes every
two seconds. The rate uses elapsed wall time including pauses and startup.
Clears count distinct result levels or advancement to a verified successive
board. Unconfirmed words include matching previews until independent evidence
arrives. The preview ratio covers the numbered queue. Recovery counts track
stall episodes followed by progress. Watch the update timestamp during USB
reconnection.

## How play works

- The normal route checks the numbered level, the complete live ring including
  duplicates, and an unambiguous catalog answer set. Every swipe needs another
  matching frame. Crossword reconstruction is optional on that route.
- A mismatch triggers an independent heading and wheel check. The first pass
  continues with untried answers. Up to three uncertain words receive a more
  deliberate second attempt. Remaining work goes to crossing analysis and
  the existing last-word recovery. Queue submissions never prove a fill.
- A fresh frame, stable bounds and the expected label gate home taps.
  Three ineffective contacts allow one retry after reconnect. If that fails,
  monitoring waits for a different recognized screen or manual F12 control.
- At 5, 10, 20, 30 and 45 seconds of stalled progress, the existing watchdog
  progressively refreshes observations, wheel evidence, contacts and solver
  state. Exhausted routes can advance the local reset. At 60 and 90 seconds,
  native recovery refreshes both HID and video because they share a tunnel.
  At 120 seconds a launch-enabled session may reopen the game without killing
  it if the current numbered puzzle is recognized before and after reconnect.
  At 180 seconds the session reconnects and monitors passively. Two fresh
  agreeing observations permit one reassessment per recognized screen until
  progress. Time thresholds run between operations. F12 pauses stay manual.
- The local SQLite event log in `diagnostics/wordscaper/levels.sqlite3`
  records queue paths, attempts, preview outcomes, measured catalog layouts
  when available, confirmations, elapsed time and recovery history. Repeated
  mismatches favor a slower start. Historical coordinates never authorize
  inputs. Automatic reconnects retain in-memory word evidence. A new process
  checks the live board again. Close the bot before deleting local history.
  Lab recordings are separate and can contain private screenshots.

## Validation and rollback

Use the existing Lab test environment. Put the four original ZIPs for the
410, 511, 531 and 538 regressions in a local directory outside the repository.
From PowerShell run the following with your recording directory substituted.

```powershell
$env:WORDSCAPER_REPLAYS = "D:\LabArchives"
$env:WORDSCAPER_410_ZIP = Join-Path $env:WORDSCAPER_REPLAYS "ios_20261228_213806_116741.zip"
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
