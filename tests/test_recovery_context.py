"""Regression cases for the reported 611 ledger and timed board recovery."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import json
import math
import threading
import numpy as np
import pytest
from PIL import Image

from wordscaper.device import numbered_queue as queue, runner, failure_reports
from wordscaper.device.reliability import Session
from wordscaper.device.supervisor import Supervisor
from wordscaper.vision import popups, navigation_ocr
from wordscaper.vision.observation import FrameObservation
from test_launch_recovery import last


def session():
    return Session(supervisor=Supervisor(Mock(slow=set(),dropped=0)))


@pytest.mark.parametrize("change",["none","wrong level","overlay","same id","missing ring","wrong bank"])
def test_611_recovery_uses_only_uncertain_answers(monkeypatch,change):
    # From the synced ledger. The physical frames and input are simulated.
    s=session()
    c=s.supervisor
    answers="CHI CHIDED DICE DICED DID DIED HID HIDE ICE ICED".split()
    entries=[dict(level=611,wheel="CDDEHI",answers=answers.copy())]
    record=s.board(611,"CDDEHI",answers)
    for w in answers:
        record.sent(w,1,"unknown" if w in ("DICED","HIDE") else "match")
    wheel=[SimpleNamespace(letter=letter,center=(
        round(360+160*math.cos(i*math.pi/3)),round(1120+160*math.sin(i*math.pi/3))))
        for i,letter in enumerate("CDDEHI")]
    c.bind(611,wheel,record)
    pixels=np.zeros((1561,720,3),dtype=np.uint8)
    pixels[260:720,100:500]=255
    frame=Image.fromarray(pixels)
    frame.info["native_frame_id"]=7
    c.remember(pixels,wheel)
    q=queue.NumberedQueue()
    for stage in (10,20,45,60,90,120):
        c.escalate(stage)
        q=queue.NumberedQueue.recover(c,q)
        assert q.record is record and q.reference is None and not q.wheel
    if change=="wrong bank":
        entries[0]["answers"].remove("CHIDED")
    monkeypatch.setattr(queue,"red_numbered_level",lambda *a:None)
    monkeypatch.setattr(queue,"detect_level",lambda *a,**k:4423 if change=="wrong level" else None)
    read=Mock(return_value=[] if change=="missing ring" else wheel)
    monkeypatch.setattr(queue,"detect_wheel_letters",read)
    times=iter(range(100))
    monkeypatch.setattr(queue,"time",SimpleNamespace(monotonic=lambda:next(times),sleep=lambda _:None))
    fresh=frame.copy()
    fresh.info["native_frame_id"]=7 if change=="same id" else 8
    if change=="overlay":
        fresh.paste("black",(100,260,500,720))
    native=Mock()
    native.capture_fresh.return_value=fresh
    native.swipe_points.return_value="match"
    def step():
        return q.step(native,FrameObservation(frame,np.asarray),entries,s,None,None,object(),
                      guard=lambda:None,to_bgr=np.asarray,same_surface=lambda *a:True,
                      build_path=runner.build_wheel_path)
    step()
    if change!="none":
        native.swipe_points.assert_not_called()
        return
    assert read.call_count==1 and read.call_args.kwargs["cache"] is None
    assert step()
    assert step() is False
    assert [call.kwargs["target"] for call in native.swipe_points.call_args_list]==["DICED","HIDE"]
    assert not record.confirmed


def test_real_timed_rebind():
    s=session()
    entries=runner.load_answer_bank("data/wordscapes_answers.json")
    q=queue.NumberedQueue()
    def identify(tag,level):
        return q.identify(FrameObservation(last(tag),runner.pil_to_bgr),entries,s,level,
                          None,None,runner._same_play_surface)
    assert identify("210642",594)
    s.supervisor.remember(q.reference,q.wheel)
    q=queue.NumberedQueue.recover(s.supervisor,q)
    assert not identify("204419",None)
    assert identify("211309",None)
    assert q.level==594 and not q.restoring


def test_report_distinguishes_prior_board(tmp_path,monkeypatch):
    c=session().supervisor
    record=Session().board(611,"CDDEHI",["HIDE"])
    c.bind(611,[SimpleNamespace(letter=x,center=(1,2)) for x in "CDDEHI"],record)
    c.remember(np.full((200,100,3),[0,0,255],dtype=np.uint8),
               [SimpleNamespace(letter=x) for x in "CDDEHI"])
    monkeypatch.setattr(failure_reports,"identify_game",
                        lambda im,cmd:"Puzzle" if im.getpixel((0,0))==(255,0,0) else None)
    c.failures=failure_reports.FailureReports(tmp_path)
    c.failure("stall 90",Image.new("RGB",(100,200),"blue"),recovery_target=90)
    c.failures.close()
    data=json.loads(next(tmp_path.glob("*.txt")).read_text())
    assert data["incident_frame_withheld"] and data["stage"]==90
    assert data["image_source"]=="previous verified board" and data["previous_board_time"]
    assert Image.open(tmp_path/data["image"]).getpixel((10,10))[0]>240


def test_popup_passes_overlap_and_fail_closed(monkeypatch):
    for name in ("detect_star_rush_timeout","detect_prize_dash"):
        monkeypatch.setattr(popups,name,lambda *a:None)
    monkeypatch.setattr(popups,"resolve_tesseract_cmd",lambda *a,**k:"test")
    barrier=threading.Barrier(2,timeout=3)
    def read(image,cmd,count=None):
        barrier.wait()
        return None if count else [("CONTINUE",160,320,99)]
    monkeypatch.setattr(popups,"_lines",read)
    close=Mock()
    monkeypatch.setattr(popups,"detect_circled_close",close)
    assert popups.detect_popup(Image.new("RGB",(320,640))) is None
    close.assert_not_called()


def test_popup_exact_cache(monkeypatch):
    clock=Mock(return_value=1.)
    monkeypatch.setattr(navigation_ocr,"time",SimpleNamespace(monotonic=clock))
    run=Mock(return_value=SimpleNamespace(stdout=b"text"))
    monkeypatch.setattr(navigation_ocr.subprocess,"run",run)
    def read(data):
        return navigation_ocr.read_navigation_ocr("mock611",data,psm=11,tsv=True)
    read(b"one")
    clock.return_value=45.
    read(b"one")
    read(b"two")
    assert run.call_count==2
    clock.return_value=101.
    read(b"one")
    assert run.call_count==3
