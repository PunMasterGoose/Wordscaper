import hashlib
import io
import json
import os
from pathlib import Path
from unittest.mock import Mock
import zipfile

from PIL import Image
import pytest

from wordscaper.device import failure_reports as reports
from wordscaper.device.supervisor import Supervisor
from wordscaper.vision.navigation_diagnostics import monitor_navigation, navigation_phase, note_ocr


@pytest.fixture
def control(tmp_path,monkeypatch):
    monkeypatch.delenv("WORDSCAPER_FAILURE_IMAGES",raising=False)
    c=Supervisor(Mock(slow=set(),dropped=0))
    c.failures=reports.FailureReports(tmp_path)
    yield c
    c.failures.close()


def test_cropped_game_evidence_and_ocr_history(tmp_path,control,monkeypatch):
    monkeypatch.setattr(reports,"identify_game",lambda *a:"Word Drop puzzle")
    frame=Image.new("RGB",(100,200),"green")
    frame.info.update(native_frame_id=22,private="unrelated",exif=b"private")
    control.log("submission",dict(word="FIRE",preview="unknown",path="secret"))
    with monitor_navigation(tmp_path):
        with navigation_phase("heading"):
            note_ocr(cached=False)
        control.failure("stall 20",frame,idle_seconds=22)
    control.failures.close()
    report,=tmp_path.glob("Wordscaper-*.txt")
    data=json.loads(report.read_text())
    assert data["frame"]=={"native_frame_id":22}
    assert data["navigation"]["ocr_launches"]==1
    assert data["navigation"]["recent_phases"][0]["phase"]=="heading"
    assert "secret" not in report.read_text()
    assert data["events"][-1]["word"]=="FIRE"
    image=tmp_path/data["image"]
    assert hashlib.sha256(image.read_bytes()).hexdigest()==data["image_sha256"]
    assert Image.open(image).size==(100,162)
    assert b"private" not in image.read_bytes()


@pytest.mark.parametrize("mode",["unknown","error","disabled"])
def test_no_unverified_image(tmp_path,control,monkeypatch,mode):
    detector=Mock(return_value=None)
    if mode=="error":
        detector.side_effect=RuntimeError("private")
    if mode=="disabled":
        control.failures.images=False
    monkeypatch.setattr(reports,"identify_game",detector)
    control.failure("stall 30",Image.new("RGB",(80,160)))
    control.failures.close()
    assert not list(tmp_path.glob("*.jpg"))
    report,=tmp_path.glob("*.txt")
    assert "private" not in report.read_text()
    if mode=="disabled":
        detector.assert_not_called()


def test_rotation_rate_limit_and_bounded_history(control,tmp_path,monkeypatch):
    detector=Mock(return_value="puzzle")
    monkeypatch.setattr(reports,"identify_game",detector)
    for i in range(150):
        control.log("stall",i)
    for stage in [20,20,30,45,60,90,120]:
        control.failure(f"stall {stage}",Image.new("RGB",(80,160)))
        control.failures.jobs.join()
    assert detector.call_count==1
    assert len(list(tmp_path.glob("*.txt")))==3
    assert not list(tmp_path.glob("*.tmp"))
    assert all(len(json.loads(p.read_text())["events"])==100 for p in tmp_path.glob("*.txt"))


def test_real_timer_and_unrelated_screen():
    directory=os.getenv("WORDSCAPER_STALL_ZIPS")
    if not directory:
        pytest.skip("Set WORDSCAPER_STALL_ZIPS to the Dec 29 archive folder")
    with zipfile.ZipFile(next(Path(directory).glob("ios_20261229_210642_*.zip"))) as z:
        item=json.loads(z.read("session.json"))["frames"][-1]
        image=Image.open(io.BytesIO(z.read(item["path"]))).convert("RGB")
        assert reports.identify_game(image,None)
        assert not reports.identify_game(Image.new("RGB",image.size,"gray"),None)
