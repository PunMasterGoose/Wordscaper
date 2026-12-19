from types import SimpleNamespace
from unittest.mock import Mock
from PIL import Image
from wordscaper.device import bank_first as bank
from wordscaper.device.runner import pil_to_bgr, _entrance_stable


def test_bank_stops_at_stable_red_fill_without_credit(monkeypatch):
    initial = Image.new("RGB",(720,1561),(20,60,100))
    for row in range(2):
        for col in range(5):
            x,y = 100+108*col,400+108*row
            initial.paste((165,190,210),(x,y,x+100,y+100))
    after = initial.copy()
    for col in range(5):
        x = 100+108*col
        after.paste((195,0,22),(x,400,x+100,500))
    assert not _entrance_stable(initial,after)
    assert _entrance_stable(after,after.copy())
    state = bank.BankFirstState(level=140,reference=pil_to_bgr(initial),
        entry={"level":140,"answers":["CORAL","ROACH"]},
        wheel=[SimpleNamespace(letter=c) for c in "ACHLOR"])
    monkeypatch.setattr(bank,"same_identity",lambda *a,**kw:True)
    device = Mock()
    device.capture.return_value = initial
    device.swipe_points.return_value = "match"
    device.capture_fresh.side_effect = [after,initial,after,after.copy()]
    handled,progress,_ = bank.play_bank_first(device,initial,[],state,
        guard=lambda:None,tesseract_cmd=None,to_bgr=pil_to_bgr,
        same_surface=lambda *a:True,build_path=lambda w,g:w,
        completion_level=lambda *a:None)
    assert handled and progress and not state.confirmed and not state.completed
    assert device.capture_fresh.call_count == 4
    assert device.swipe_points.call_count == 1


def test_late_first_red_frame_gets_a_second_check_before_results_ocr(monkeypatch):
    initial = Image.new("RGB", (720, 1561), (20, 60, 100))
    after = initial.copy()
    for col in range(5):
        x = 100 + 108*col
        after.paste((195, 1, 3), (x, 400, x+100, 500))
    state = bank.BankFirstState(level=146, reference=pil_to_bgr(initial),
        entry={"level":146, "answers":["YELLS", "SELL"]},
        wheel=[SimpleNamespace(letter=c) for c in "ELLSY"])
    clock = [0.]
    monkeypatch.setattr(bank.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(bank, "same_identity", lambda *a, **kw: not kw.get("verifying"))
    device = Mock()
    device.capture.return_value = initial
    device.swipe_points.return_value = "match"
    def capture(*a, **kw):
        clock[0] = 1.41 if clock[0] == 0 else clock[0] + .06
        return after.copy()
    device.capture_fresh.side_effect = capture
    completion = Mock(return_value=None)
    handled, progress, _ = bank.play_bank_first(device, initial, [], state,
        guard=lambda: None, tesseract_cmd=None, to_bgr=pil_to_bgr,
        same_surface=lambda *a: True, build_path=lambda w,g: w,
        completion_level=completion)
    assert handled and progress and not state.confirmed
    assert device.capture_fresh.call_count == 2
    completion.assert_not_called()
