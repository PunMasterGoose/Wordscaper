"""Recovery from a stale answer-list level without guessing the next number."""
import json
import os
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock
import zipfile

import pytest
from PIL import Image

from wordscaper.device import answer_list as mode
from wordscaper.device import runner as ui
from wordscaper.device.supervisor import Supervisor
from wordscaper.vision.level_button import LevelButton


def test_recorded_home_replaces_old_level_after_timeout(monkeypatch):
    path = os.getenv("WORDSCAPER_1472_ZIP")
    if not path:
        pytest.skip("Supply the 072807 home stall recording")
    with zipfile.ZipFile(path) as z:
        rows = json.loads(z.read("session.json"))["frames"]
        def read(i):
            with z.open(rows[i]["path"]) as stream:
                frame = Image.open(stream).convert("RGB")
            frame.info.update(rows[i])
            return frame
        first,second,third = map(read,(2,3,4))
    changed = Image.new("RGB",first.size)
    control = Supervisor(Mock(dropped=0))
    control.level = 1456
    control.record = SimpleNamespace(answers=set(),confirmed=set())
    control.list_pending = {"EARFUL"}
    control.surface = object()
    control.cleared.add(1455)
    args = SimpleNamespace(_control=control,max_words=0,tesseract_cmd=None,_perpetual_active=True)
    native,stop = Mock(),Event()
    native.capture.side_effect = [first,first,changed,mode.StopRequested()]
    native.capture_fresh.side_effect = [second,third,changed,changed]
    # The first conflicting screen at 29 seconds must not even request
    # confirmation. A later scan at 30 seconds can start verification.
    def wait(seconds):
        assert seconds==.4
        native.capture_fresh.assert_not_called()
    monkeypatch.setattr(mode,"time",SimpleNamespace(
        monotonic=Mock(side_effect=[0,29,30,31]),sleep=wait))
    mode.play(native,args,stop,Mock(),[{"level":1472}])
    native.tap.assert_called_once()
    assert native.tap.call_args.args[0] is third
    assert abs(native.tap.call_args.args[1][1]-1094)<6
    assert control.opened==1472 and control.permits(1472)
    assert control.record is None and control.surface is None and not control.list_pending
    assert control.cleared=={1455}
    assert control.recoveries==control.recovered==1
    native.swipe_points.assert_not_called()


@pytest.mark.parametrize("fault",["stale","wrong","moved","missing","overlay","no_home"])
def test_conflicting_home_never_taps_without_three_valid_frames(monkeypatch,fault):
    def frame(i):
        image = Image.new("RGB",(720,1561))
        image.info["native_frame_id"] = i
        return image
    button = LevelButton(1472,(194,1053,336,82))
    other = {"wrong":LevelButton(4472,button.bounds),
             "moved":LevelButton(1472,(194,1093,336,82)),
             "missing":None}.get(fault,button)
    native = Mock()
    native.capture_fresh.side_effect = [frame(2),frame(2 if fault=="stale" else 3)]
    monkeypatch.setattr(ui,"home_landmarks",lambda image:fault!="no_home")
    monkeypatch.setattr(ui,"detect_level_button",Mock(side_effect=[button,other]))
    monkeypatch.setattr(ui,"detect_circled_close",Mock(side_effect=[None,object() if fault=="overlay" else None]))
    monkeypatch.setattr(ui,"detect_star_rush_timeout",lambda *a:None)
    monkeypatch.setattr(ui,"prize_dash_panel",lambda *a:None)
    def check():
        return ui.open_level_if_visible(native,frame(1),guard=lambda:None,button=button,resync_home=True)
    if fault=="stale":
        with pytest.raises(ValueError):
            check()
    else:
        assert check()[1] is None
    native.tap.assert_not_called()
