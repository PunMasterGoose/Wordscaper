# PhoneBot Lab

Wordscaper is the first game adapter. Android uses the same game runner and answer lookup as iPhone. The transport, progress monitoring and reporting are separate from the game. Other games need their own startup detector, runner and progress signals.

## Windows setup

Run from the checkout root with Python 3.10 or later and Tesseract installed. Keep your dictionary and audited catalog in data. A separate worktree needs its own copy of both files.

```powershell
py -m pip install -e .
py -m unittest discover -s tests -p test_phonebot_lab.py -v
```

The tests use simulated device responses. For live testing create a portrait Android Studio virtual phone with Google Play and SDK Platform Tools. Use a separate test profile without purchases or linked game progress. Install Wordscapes, finish onboarding manually and leave a puzzle open. Use a tall display close to the iPhone capture ratio of 720 by 1561. Check the emulator serial in Device Manager or run adb devices. Substitute your serial below. Pass --adb with the executable path if needed.

```powershell
py -m phonebotcore.lab probe --serial emulator-5554
```

Check last.png in the printed folder. Probe only reads the foreground game. The following run permits real game input, launches the game and waits for a recognized screen. Supervise the first trial. Ctrl+C stops it.

```powershell
py -m phonebotcore.lab run --serial emulator-5554 --execute --seconds 600 --stall 90 --recover-once --snapshot-on-stall
```

The adapter checks emulator properties, package and focus. Input uses Android touchscreen motion events. Android layouts, permission prompts, gesture timing and event availability may differ. Lab does not configure iPhone DNS or touch an iPhone. An unrecognized startup screen or lost focus stops the trial.

## Read the evidence

Each trial creates a local lab-runs subdirectory. Read report.json for exit reason, word confirmations, distinct reported level completions and recovery counts. Inspect events.jsonl for the answer bank path and size, decisions, and attempted gestures. Progress comes from recognized solver messages. Repeated confirmations can inflate word counts. A duration exit alone does not prove successful gameplay.

The watchdog checks elapsed time at solver and device checkpoints. Blocking calls may delay stopping. With --recover-once, the first stall saves first-stall.png if available and retries the solver once on a freshly recognized screen. A final stall can request a named virtual device snapshot if supported. Check events.jsonl for success. Snapshots remain in the emulator and may contain account data. Keep them private. The local folder retains up to 15 recent sampled frames, last.png when available, and solver diagnostics. Remove old runs and emulator snapshots when no longer needed.

## Replay a failure without a device

Put your own captures beside a cases.json file. Paths are relative to the manifest. Each frame must independently meet the expected fields. A region checks the detected tap center against normalized left, top, right and bottom bounds.

```json
[
  {"name":"Star Rush decline","frames":["timeout.png"],"detector":"popup",
   "expected":{"label":"STAR RUSH LOSE BONUS"},"region":[0.12,0.575,0.48,0.62]},
  {"name":"Hard entrance","frames":["hard.png"],"detector":"home",
   "expected":{"label":"LEVEL 226"},"region":[0.27,0.67,0.73,0.73]},
  {"name":"Dark board","frames":["236.png"],"detector":"grid",
   "expected":{"label":"GRID","level":236,"tiles":56,"slots":19}},
  {"name":"No popup on board","frames":["236.png"],"detector":"popup",
   "expected":{"label":null}}
]
```

```powershell
py -m phonebotcore.lab replay .\cases.json
```

Other detectors include drop for the Word Drop entrance and startup for game readiness. Grid uses the colored crossword detector. Replay checks recognition only. A mismatch exits nonzero and records observations in report.json.

Before using a fix on iPhone, rerun the failed case, check several emulator level transitions and inspect the action history. Then verify swipes and navigation on the actual iPhone with the existing ios command. Emulator results cannot validate USB timing or iOS overlays.

## Native iPhone mirror port

The regular ios command now chooses a free loopback port automatically on
each USB or Wi-Fi connection. The chosen port is printed. An explicit
--port number requires that exact port. Use --port 0 for automatic selection.

To apply only this fix to an older separate Wordscaper checkout, run from
the updated Lab directory. Adjust the path if your original checkout is
elsewhere.

```powershell
py tools/backport_native_port.py --repo ..\Wordscaper\Wordscaper --check
py tools/backport_native_port.py --repo ..\Wordscaper\Wordscaper
```

The backport checks known source anchors before writing and leaves existing
data and unrelated code alone. It does not commit or merge changes. Review
the resulting git diff before committing the indicated files. The new port
is selected immediately before starting the video service in automatic
mode. The video service binds its own socket, so a competing process could
still win the brief handoff race. Close other native iPhone mirroring
sessions before running the bot.

Replay also accepts the wheel detector with expected fields label WHEEL,
letters (the sorted wheel letters, including duplicates) and count. The
grid detector reports filled and slot_lengths as well as tiles and slots.
A countdown can obscure the visible level heading, leaving level null
even when the solver can identify a unique catalog match from the wheel
and exact slot-length inventory.

## iPhone session recording (emulator optional)

When the emulator is too slow, record the native bot's normal activity instead.
The feature is opt-in and uses existing captured images and existing input; it
does not send extra touches or request another screenshot. Start in the Lab
checkout with the game open, then press F12 as usual:

```powershell
py -m wordscaper.cli ios --dictionary data/enable1.txt --max-words 0 --record-session
```

The printed folder is under `lab-runs/ios-sessions`. Each new native solver
connection gets a separate local recording. There is no upload. Keep Wordscapes
foreground and avoid showing private content on your phone while recording;
recordings can contain whatever the bot sees. Esc stops the normal bot.
When a native recording ends, the recorder automatically writes a sibling
`ios_*.zip` archive containing its final manifest, event logs (including any
rotated segment), and retained screenshots. Share just that ZIP when asking
for help. The original folder remains available for local replay. Packaging
runs only at shutdown, and the archive name is published only when complete.
A force-terminated process or disk failure can leave originals without a ZIP.
ZIP files and session folders both use disk space until manually removed.

- `session.json`: live list of retained frames and recorder status.
- `events.jsonl`: timestamped console output, input attempts, before/after frame
  references, transport results and errors. A returned swipe does not establish
  that the game accepted the word.
- `frames/`: exact PNGs sampled at roughly one second and at action boundaries.
  The asynchronous writer keeps the most recent 120 frames by default (change
  with `--record-frames`), with a 128 MiB retained-image limit per connection.
  The event log rotates at 8 MiB and keeps one previous segment; queue saturation
  can drop evidence, reported in the manifest. Close viewers if they lock old
  files. Disk errors disable recording, not gameplay. Older session directories
  stay on disk until you remove them.

Use the latest recording's own retained images without either device connected.
For example, in PowerShell:

```powershell
$session = Get-ChildItem .\lab-runs\ios-sessions -Directory |
    Sort-Object Name -Descending | Select-Object -First 1
py -m phonebotcore.lab session-replay "$($session.FullName)" --detector popup --limit 12
py -m phonebotcore.lab session-replay "$($session.FullName)" --detector home --selection actions --limit 20
```

The offline result lists recognition output, errors, and processing times for
each selected saved image. Use `--detector wheel` or `--detector grid` for puzzle
failures. These observations are **not** gameplay passes or ground truth.
For a regression assertion, label the relevant retained image in a normal
`cases.json` manifest beside the session, then use the existing `lab replay`
command. Copy critical screenshots into a durable private test folder before
the rolling buffer evicts them. Replaying observations cannot predict how the
game would react to different taps; native live testing is still required.

If a verified numbered LEVEL button remains on screen after a touch, the bot
now retries with a longer contact and then a different interior point (on
native iPhone). It rechecks the label before each input. On three failed
transitions it pauses rather than tapping indefinitely. Check the game and
press F12 to retry, or Esc to archive the recording. The last screenshot and
attempt details are also written to `diagnostics/home_input_stall.png` and
`diagnostics/home_input_stall.json` when writable. A returned HID call is not
proof that the app received the touch; these retries cannot guarantee recovery
from an actual game freeze.

Colored numbered puzzles also have a bounded last-resort recovery. If two
attempts at a catalog word are unconfirmed and it still fits a visible
crossing, the native solver can make one slower, deliberate attempt (using
different identical-letter positions where possible). Native colored-board
verification waits up to 6.5 seconds for delayed video (up to ten seconds
if a late exact preview proves the gesture is still arriving) but advances
as soon as two frames confirm newly colored tiles. Selection text is not evidence
of acceptance by itself. Three exhausted catalog scans pause the solver
with its remaining candidates in the existing red crossword diagnostics.
No unrelated dictionary guesses are introduced for an exact catalog match.

### Catalog identity when the heading is hidden

Star Rush lemon and Crest violet faces indicate a numbered board, even if
the level number is covered by a countdown or notification. If the number
is unreadable, the solver checks the exact wheel multiset and independently
measured slot lengths. For a slightly malformed lattice, at least two
observed complete words must agree with one unique nearby catalog shape.
An ambiguous numbered board waits for better evidence rather than switching
to global dictionary guesses. F12 retains a prior matched colored-board
level only when a fresh image verifies the same physical wheel and board.
The distinct Word Drop special mode still uses its own dynamic candidates.

Violet filled squares use their own palette and square boundary checks,
including translucent decorated blanks. Gold scenery is not considered
a filled face on a violet board.
