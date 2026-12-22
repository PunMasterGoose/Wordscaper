import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import redirect_stdout
from unittest import TestCase
from unittest.mock import Mock,patch

from PIL import Image

from phonebotcore.lab.android import Emulator,DeviceError
from phonebotcore.lab.report import Console,Run,EndRun
from phonebotcore.lab.replay import replay
from phonebotcore.lab.__main__ import PACKAGE,main,Controls


class LabTest(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        quiet=redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__,None,None,None)
        self.clock=0
        self.run=Run(self.root,60,10,clock=lambda:self.clock)
        self.addCleanup(self.run.log.close)
        self.d=Emulator("emulator-5554",PACKAGE,execute=True)
        self.d.verified=True
        self.frame=Image.new("RGB",(720,1560))
        self.frame.info["physical"]=(1080,2340)

    def test_wrong_device_and_package(self):
        with self.assertRaises(ValueError):
            Emulator("abcdef",PACKAGE)
        with self.assertRaises(ValueError):
            Emulator("emulator-5554","abc; other")
        self.d.shell=Mock(return_value="0")
        with self.assertRaises(DeviceError):
            self.d.connect()

    def test_focus_is_exact(self):
        self.d.shell=Mock(return_value="mCurrentFocus=Window{abc u0 "+PACKAGE+"/.Main}")
        self.assertTrue(self.d.focused())
        self.d.shell.return_value="mCurrentFocus=Window{abc u0 "+PACKAGE+".other/.Main}"
        self.assertFalse(self.d.focused())
        with self.assertRaises(DeviceError):
            self.d.tap(self.frame,(20,50))

    def test_probe_never_touches(self):
        self.d.execute=False
        self.d.shell=Mock()
        with self.assertRaises(DeviceError):
            self.d.tap(self.frame,(200,250))
        self.d.shell.assert_not_called()

    def test_complete_adb_probe(self):
        buffer=io.BytesIO()
        Image.new("RGB",(360,780)).save(buffer,"PNG")
        focus=("mCurrentFocus=Window{abc u0 "+PACKAGE+"/.Main}").encode()
        with patch("subprocess.run",side_effect=[Mock(stdout=s) for s in
             (b"1",b"package:/app.apk",focus,buffer.getvalue(),focus)]) as command:
            self.assertEqual(main(["probe","--serial","emulator-5554","--output",str(self.root)]),0)
            for c in command.call_args_list:
                self.assertEqual(c.args[0][1:3],["-s","emulator-5554"])
                self.assertNotIn("input",c.args[0])
        with Image.open(next(self.root.glob("*/last.png"))) as im:
            self.assertEqual(im.size,(720,1560))

    def test_full_path_normalized(self):
        self.d.focused=Mock(return_value=True)
        self.d.shell=Mock()
        self.d.tap(self.frame,(300,600))
        self.d.shell.assert_called_once_with("input","tap","450","900")
        self.d.swipe_points(self.frame,[(20,40),(80,100),(100,200)])
        cmd=self.d.shell.call_args.args[0]
        self.assertEqual(cmd.count("DOWN"),1)
        self.assertIn("MOVE 120 150",cmd)
        self.assertTrue(cmd.endswith("UP 150 300"))
        with self.assertRaises(DeviceError):
            self.d.tap(self.frame,(720,100))

    def test_release_after_interrupted_gesture(self):
        self.d.focused=Mock(return_value=True)
        self.d.shell=Mock(side_effect=[DeviceError("failure"),""])
        with self.assertRaises(DeviceError):
            self.d.swipe_points(self.frame,[(100,200),(300,400)])
        self.assertTrue(self.d.shell.call_args.args[0].endswith("UP 450 600"))

    def test_snapshots_require_confirmation(self):
        self.d.call=Mock(return_value=b"KO: disabled")
        with self.assertRaises(DeviceError):
            self.d.snapshot("lab_123")
        self.d.call.return_value=b"OK\n"
        self.d.snapshot("lab_123")
        self.d.call.assert_called_with("emu","avd","snapshot","save","lab_123",timeout=60)

    def test_watchdog_and_report(self):
        out=Console(self.run,io.StringIO())
        self.clock=6
        out.write("Recovery: fresh scan in 3s\nBank-first conf")
        out.write("irmed CAT; 1/4 this session.\nLevel 236 complete. Collected level reward.\n")
        self.clock=12
        out.write("Level 236 complete. Waiting for LEVEL 237.\n")
        self.run.event("swipe_attempt",word="CAT")
        self.clock=16
        with self.assertRaisesRegex(EndRun,"stalled"):
            self.run.guard()
        data=self.run.finish("stalled")
        self.assertEqual(data["distinct_reported_level_completions"],1)
        self.assertEqual(data["reported_word_confirmations"],1)
        self.assertEqual(data["recovery_sequences_followed_by_progress"],1)

    def test_intervention_and_duration_end(self):
        controls=Controls(self.run)
        self.assertTrue(controls.wait_to_start(None))
        with self.assertRaises(EndRun):
            controls.wait_to_start(None)
        self.clock=61
        with self.assertRaisesRegex(EndRun,"duration reached"):
            self.run.guard()

    def test_ring_buffer_and_case_failure(self):
        frame=Image.new("RGB",(180,390))
        for n in range(22):
            self.clock=n
            self.run.sample(frame)
        self.run.finish("stalled")
        self.assertEqual(len(list(self.run.path.glob("frame_*.png"))),15)
        manifest=self.run.path/"cases.json"
        manifest.write_text(json.dumps([dict(detector="home",frames=["last.png"],
            expected={"label":None}),dict(detector="home",frames=["missing.png"],
            expected={"label":None})]))
        self.assertEqual(replay(manifest,self.root/"out"),1)
        self.assertEqual(json.loads((self.root/"out/report.json").read_text())["passed"],1)

    def test_region_checks_every_frame(self):
        self.frame.save(self.root/"frame.png")
        manifest=self.root/"manifest.json"
        manifest.write_text(json.dumps([dict(detector="popup",frames=["frame.png"]*2,
            expected={"label":"LOSE"},region=[.1,.5,.45,.7])]))
        with patch("phonebotcore.lab.replay.inspect_frame",side_effect=[
            {"label":"LOSE","point":[212,932]},{"label":"LOSE","point":[510,932]}]):
            self.assertEqual(replay(manifest,self.root/"region"),1)

    def test_endurance_stall_retry_and_snapshot(self):
        runner=Mock(DIAGNOSTICS=self.root)
        data=self.root/"data.txt"
        data.write_text("CAT\n")
        fake=Mock()
        fake.capture.return_value=self.frame
        fake.focused.return_value=True
        old=runner.DIAGNOSTICS
        runner_patch=patch("wordscaper.device.runner",runner,create=True)
        runner_patch.start()
        self.addCleanup(runner_patch.stop)
        with patch("phonebotcore.lab.__main__.Emulator",return_value=fake), \
             patch.dict("sys.modules", {"wordscaper.vision.startup": Mock(game_screen_ready=Mock(return_value="Level 236 puzzle"))}), \
             patch("wordscaper.vision.tesseract.resolve_tesseract_cmd",return_value="tesseract"), \
             patch.object(runner,"run_interactive",side_effect=EndRun("stalled")) as play:
            code=main(["run","--execute","--serial","emulator-5554","--output",str(self.root),
                       "--recover-once","--snapshot-on-stall","--answer-bank",str(data),"--dictionary",str(data)])
        self.assertEqual(code,1)
        self.assertEqual(play.call_count,2)
        self.assertEqual(old,runner.DIAGNOSTICS)
        fake.snapshot.assert_called_once()
        report=json.loads(next(self.root.glob("*/report.json")).read_text())
        self.assertEqual(report["reason"],"stalled")
        self.assertEqual(report["events"]["restart_solver"],1)
