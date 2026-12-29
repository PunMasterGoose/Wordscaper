"""One recorder across native sessions, including reused frame IDs."""
from types import SimpleNamespace
from unittest.mock import Mock
from pathlib import Path
import time
import io
import json
import os
import zipfile

from PIL import Image
import pytest

from wordscaper.device import native_ios, runner
from wordscaper.device.supervisor import Supervisor
from wordscaper.device.reliability import Session
from wordscaper.device.numbered_queue import NumberedQueue, detect_wheel_letters
from wordscaper.vision.observation import FrameObservation


def test_launch_boundary(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    args=SimpleNamespace(record_session=True,record_frames=3)
    def play(native,*args,**kwargs):
        frame=native.capture()
        native.tap(frame,(3,5))
    def connections(args):
        for i in range(12):
            device=Mock()
            frame=Image.new("RGB",(40,90),(i,0,0))
            frame.info["native_frame_id"]=1
            device.capture.return_value=frame
            runner.run_interactive(device,args,None)
            device.tap.assert_called_once()
            # Model separate connections, not a burst of 12 in one
            # millisecond that deliberately overflows the bounded queue.
            deadline=time.monotonic()+2
            while args._launch_recording.recorder.queue.qsize() and time.monotonic()<deadline:
                time.sleep(.005)
        assert not list(tmp_path.rglob("*.zip"))
    monkeypatch.setattr(native_ios,"_run_connections",connections)
    monkeypatch.setattr(runner,"_run_interactive",play)
    native_ios.run_native(args)
    root=tmp_path/"lab-runs"/"ios-sessions"
    assert len([p for p in root.iterdir() if p.is_dir()])==1
    archive,=root.glob("*.zip")
    with zipfile.ZipFile(archive) as z:
        frames=json.loads(z.read("session.json"))["frames"]
        assert len(frames)==3
        assert Image.open(io.BytesIO(z.read(frames[-1]["path"]))).getpixel((0,0))==(11,0,0)
        events=[json.loads(x) for x in z.read("events.jsonl").splitlines()]
        assert [e["action_id"] for e in events if e["event"]=="action_start"]==list(range(1,13))
        assert sum(e["event"]=="native_stream" for e in events)==12


def last(tag):
    folder=os.getenv("WORDSCAPER_STALL_ZIPS")
    if not folder:
        pytest.skip("Set WORDSCAPER_STALL_ZIPS to the Dec 29 recording directory")
    with zipfile.ZipFile(next(Path(folder).glob(f"ios_20261229_{tag}_*.zip"))) as z:
        item=json.loads(z.read("session.json"))["frames"][-1]
        frame=Image.open(io.BytesIO(z.read(item["path"]))).convert("RGB")
        frame.info.update(item)
        return frame


def test_completion_banner():
    assert runner.completion_level(last("204419"))==592
    assert runner.completion_level(last("203616")) is None


def test_timer_reconnect_preserves_queue():
    control=Supervisor(Mock(slow=set(),dropped=0))
    session=Session(supervisor=control)
    entries=runner.load_answer_bank("data/wordscapes_answers.json")
    def identify(frame,level):
        q=NumberedQueue()
        assert q.identify(FrameObservation(frame,runner.pil_to_bgr),entries,session,level,
                          None,None,runner._same_play_surface)
        return q
    q=identify(last("210642"),594)
    assert len(q.record.answers)==13
    for word in ("BULLET","BELL","BELT","BLUE","BULL"):
        assert word in q.record.answers
        q.record.sent(word,1,"match")
    control.remember(q.reference,q.wheel)
    for tag in ("210932","211037","211124","211235","211309"):
        image=runner.pil_to_bgr(last(tag))
        assert control.same_board(image,runner._same_play_surface)
    image[300:700]=0
    assert not control.same_board(image,runner._same_play_surface)
    assert not control.same_board(runner.pil_to_bgr(last("204419")),runner._same_play_surface)
    restored=identify(last("211309"),control.level)
    assert restored.record is q.record
    assert len(restored.record.answers-restored.record.attempts.keys())==8


def test_opt_in_report(tmp_path,monkeypatch):
    from wordscaper.device.supervisor import RunReport
    monkeypatch.delenv("WORDSCAPER_REPORT_DIR",raising=False)
    assert RunReport().folder is None
    monkeypatch.setenv("WORDSCAPER_REPORT_DIR",str(tmp_path))
    r=RunReport()
    r.update(1,594,"submission",dict(word="BET",preview="unknown",path="private"),{"Level":594})
    r.update(2,594,"stall",60,{"Level":594})
    report,=tmp_path.iterdir()
    text=report.read_text()
    assert "BET unknown" in text and "stall 60" in text and "private" not in text
