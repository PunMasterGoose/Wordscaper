"""Recording is observational: no extra device calls, no gameplay assertions."""
from contextlib import redirect_stdout
import io
import json
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image

from phonebotcore.lab.session import SessionRecorder, RecordedTransport, replay_session
from phonebotcore.lab.__main__ import main


def frame(number):
    image = Image.new("RGB", (72, 156), (number, 20, 40))
    image.info["native_frame_id"] = number
    return image


class RecordingTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.clock = 1.0

    def recorder(self, **kwargs):
        r = SessionRecorder(self.root, clock=lambda: self.clock, **kwargs)
        self.addCleanup(r.close)
        return r

    @staticmethod
    def events(r):
        return [json.loads(row) for row in (r.path/"events.jsonl").read_text().splitlines()]

    def test_before_after_without_additional_captures_and_preview_state(self):
        r = self.recorder()
        raw = Mock(_pending_preview=("preview", 1, 2))
        first, second = frame(1), frame(2)
        raw.capture.return_value = first
        raw.capture_fresh.side_effect = [None,first,second]
        raw.swipe_points.return_value = "match"
        device = RecordedTransport(raw,r)
        self.assertIs(device.capture(),first)
        self.assertEqual(device.swipe_points(first,[(1,3),(9,14)],target="CAT"),"match")
        self.assertEqual(device._pending_preview,("preview",1,2))
        device._pending_preview = None
        self.assertIsNone(raw._pending_preview)
        self.assertIsNone(device.capture_fresh(first,timeout=0))
        self.assertIs(device.capture_fresh(first),first)
        self.assertIs(device.capture_fresh(first),second)
        device.console_line("Confirmed CAT")
        r.close()
        self.assertEqual(raw.capture.call_count,1)
        self.assertEqual(raw.capture_fresh.call_count,3)
        raw.swipe_points.assert_called_once_with(first,[(1,3),(9,14)],target="CAT")
        events = self.events(r)
        action = next(e for e in events if e["event"]=="action_start")
        after = next(e for e in events if e["event"]=="after_action")
        self.assertEqual(action["word"],"CAT")
        self.assertEqual(after["action_id"],action["action_id"])
        with Image.open(r.path/action["before_frame"]) as im:
            self.assertEqual(im.getpixel((0,0)),(1,20,40))
        with Image.open(r.path/after["frame"]) as im:
            self.assertEqual(im.getpixel((0,0)),(2,20,40))
        self.assertEqual(len(list(r.frames_path.glob("*.png"))),2)
        self.assertTrue(any(e["event"]=="console" for e in events))

    def test_rolling_frame_bound_and_live_manifest(self):
        r = self.recorder(max_frames=3)
        for n in range(8):
            self.clock += 1
            r.frame(frame(n),reason="sample")
        r.close()
        data = json.loads((r.path/"session.json").read_text())
        self.assertEqual(data["status"],"solver stopped")
        self.assertEqual(len(data["frames"]),3)
        self.assertEqual([f["native_frame_id"] for f in data["frames"]],[5,6,7])
        self.assertEqual(len(list(r.frames_path.glob("*.png"))),3)
        self.assertTrue(all((r.path/f["path"]).is_file() for f in data["frames"]))
        self.assertLessEqual(data["retained_frame_bytes"],r.max_bytes)

    def test_zip_contains_final_manifest_retained_frames_and_rotated_log(self):
        r=self.recorder(max_frames=2)
        self.assertFalse(r.archive_path.exists())
        with patch("phonebotcore.lab.session.MAX_LOG_BYTES",600):
            for n in range(6):
                r.frame(frame(n),reason="sample",force=True)
                r.event("console",text="test "*30)
            r.close()
        self.assertTrue(r.archive_ready)
        self.assertFalse(r.archive_path.with_suffix(".zip.tmp").exists())
        manifest=json.loads((r.path/"session.json").read_text())
        self.assertEqual(manifest["status"],"solver stopped")
        with zipfile.ZipFile(r.archive_path) as archive:
            self.assertIsNone(archive.testzip())
            self.assertEqual(json.loads(archive.read("session.json")),manifest)
            expected={"session.json","events.jsonl","events.previous.jsonl",
                      *(f["path"] for f in manifest["frames"])}
            self.assertEqual(set(archive.namelist()),expected)
            for name in expected:
                self.assertEqual(archive.read(name),(r.path/name).read_bytes())
        self.assertEqual(len(manifest["frames"]),2)

    def test_archive_failure_preserves_originals_and_does_not_raise(self):
        r=self.recorder()
        r.frame(frame(1),reason="sample")
        with patch("phonebotcore.lab.session.zipfile.ZipFile",side_effect=OSError("disk full")):
            r.close()
        self.assertFalse(r.archive_ready)
        self.assertIn("disk full",r.archive_error)
        self.assertFalse(r.archive_path.exists())
        self.assertFalse(r.archive_path.with_suffix(".zip.tmp").exists())
        self.assertTrue((r.path/"session.json").is_file())
        self.assertTrue((r.path/"events.jsonl").is_file())
        self.assertEqual(len(list(r.frames_path.glob("*.png"))),1)

    def test_failed_input_is_propagated_once(self):
        r = self.recorder()
        raw = Mock()
        raw.tap.side_effect = RuntimeError("device lost")
        device = RecordedTransport(raw,r)
        image = frame(1)
        with self.assertRaisesRegex(RuntimeError,"device lost"):
            device.tap(image,(12,14))
        r.close()
        raw.tap.assert_called_once_with(image,(12,14))
        self.assertTrue(any(e["event"]=="action_error" for e in self.events(r)))
        self.assertFalse(any(e["event"]=="action_end" for e in self.events(r)))

    def test_failed_writer_does_not_stop_phone_or_add_input(self):
        r = self.recorder()
        raw = Mock()
        raw.capture.return_value = frame(3)
        device = RecordedTransport(raw,r)
        with patch.object(r,"_save",side_effect=OSError("disk unavailable")):
            image = device.capture()
            self.assertTrue(r.failed.wait(timeout=2))
            device.tap(image,(4,5))
        r.close()
        raw.tap.assert_called_once_with(image,(4,5))
        raw.capture.assert_called_once()
        data=json.loads((r.path/"session.json").read_text())
        self.assertEqual(data["status"],"recording failed")
        self.assertIn("disk unavailable",data["error"])

    def test_queue_pressure_drops_evidence_without_blocking_input(self):
        r = self.recorder()
        entered, release = Event(), Event()
        save = r._save
        def blocked(event,image):
            entered.set()
            release.wait(timeout=3)
            return save(event,image)
        raw = Mock()
        device = RecordedTransport(raw,r)
        with patch.object(r,"_save",side_effect=blocked):
            r.frame(frame(1),reason="sample",force=True)
            self.assertTrue(entered.wait(timeout=1))
            try:
                for n in range(2,50):
                    r.frame(frame(n),reason="sample",force=True)
                self.assertGreater(r.dropped,0)
                device.tap(frame(50),(4,5))
                raw.tap.assert_called_once()
                self.assertFalse(release.is_set())
            finally:
                release.set()
            r.close()
        data = json.loads((r.path/"session.json").read_text())
        self.assertGreater(data["dropped_queue_items"],0)

    def test_replay_only_observations_no_device_access(self):
        r = self.recorder()
        raw = Mock()
        one,two,three=frame(1),frame(2),frame(3)
        raw.capture.side_effect=[one,two,three]
        device=RecordedTransport(raw,r)
        device.capture()
        device.tap(one,(4,5))
        device.capture()
        self.clock += 2
        device.capture()
        r.close()
        dest = self.root/"replay"
        with patch("phonebotcore.lab.replay.inspect_frame",
                   side_effect=lambda f,*a: {"label":str(f.getpixel((0,0))[0])}) as detector:
            self.assertEqual(replay_session(r.path,dest,"home",selection="actions"),0)
        report=json.loads((dest/"report.json").read_text())
        self.assertEqual(report["total"],2)
        self.assertEqual([r["observation"]["label"] for r in report["observations"]],["1","2"])
        self.assertFalse(report["ground_truth"])
        self.assertEqual(detector.call_count,2)
        self.assertEqual(raw.capture.call_count,3)
        raw.tap.assert_called_once()

    def test_cli_session_replay_routes_offline(self):
        with patch("phonebotcore.lab.session.replay_session",return_value=0) as replay, \
             patch("wordscaper.vision.tesseract.resolve_tesseract_cmd",return_value="tess"), \
             patch("phonebotcore.lab.__main__.Emulator") as emulator:
            self.assertEqual(main(["session-replay",str(self.root),"--detector","popup",
                                   "--limit","3","--selection","actions"]),0)
        emulator.assert_not_called()
        self.assertEqual(replay.call_args.kwargs["cmd"],"tess")
        self.assertEqual(replay.call_args.kwargs["limit"],3)

    def test_held_tap_records_contact_duration_without_extra_input(self):
        r=self.recorder()
        raw=Mock()
        device=RecordedTransport(raw,r)
        first=frame(1)
        device.tap(first,(15,30),hold=.15)
        r.close()
        raw.tap.assert_called_once_with(first,(15,30),hold=.15)
        action=next(e for e in self.events(r) if e['event']=='action_start')
        self.assertEqual(action['hold_seconds'],.15)

    def test_frame_health_is_preserved_in_archive_metadata(self):
        r=self.recorder()
        im=frame(1)
        im.info.update(native_frame_interval=.15,native_conversion_age=.08,native_replaced_images=2)
        r.frame(im,reason="sample",force=True)
        r.close()
        event=next(e for e in self.events(r) if e["event"]=="frame")
        self.assertEqual(event["native_frame_interval"],.15)
        self.assertEqual(event["native_conversion_age"],.08)
        self.assertEqual(event["native_replaced_images"],2)
