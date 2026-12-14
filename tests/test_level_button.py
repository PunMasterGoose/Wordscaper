import cv2
import numpy as np
from PIL import Image

from wordscaper.vision import level_button
from wordscaper.device import runner


def home_image():
    image = np.full((1561, 720, 3), (40, 85, 50), np.uint8)
    x0, x1, y0, y1, r = 189, 531, 1097, 1185, 44
    cv2.rectangle(image, (x0+r, y0), (x1-r, y1), (20, 40, 25), -1)
    for x in (x0+r, x1-r):
        cv2.circle(image, (x, y0+r), r, (20, 40, 25), -1)
        cv2.ellipse(image, (x, y0+r), (r,r), 0, 90 if x == x0+r else -90,
                    270 if x == x0+r else 90, (255,255,255), 2)
    cv2.line(image, (x0+r,y0), (x1-r,y0), (255,255,255), 2)
    cv2.line(image, (x0+r,y1), (x1-r,y1), (255,255,255), 2)
    cv2.putText(image, "LEVEL 17", (260,1154), cv2.FONT_HERSHEY_SIMPLEX,
                1.2, (255,255,255), 2)
    return image


def test_detects_numbered_capsule(monkeypatch):
    monkeypatch.setattr(level_button, "resolve_tesseract_cmd", lambda *a, **k: "tesseract")
    monkeypatch.setattr(level_button.pytesseract, "image_to_string", lambda *a, **k: "LEVEL17\n")
    result = level_button.detect_level_button(home_image())
    assert result is not None
    assert result.level == 17
    assert abs(result.center[0] - 360) <= 2
    assert abs(result.center[1] - 1141) <= 2


def test_rejects_other_capsule_labels(monkeypatch):
    monkeypatch.setattr(level_button, "resolve_tesseract_cmd", lambda *a, **k: "tesseract")
    monkeypatch.setattr(level_button.pytesseract, "image_to_string", lambda *a, **k: "LEVEL")
    assert level_button.detect_level_button(home_image()) is None


def test_rejects_wheel_and_plain_background():
    image = np.full((1561,720,3), 80, np.uint8)
    cv2.circle(image, (360, 1140), 200, (255,255,255), 3)
    assert level_button.detect_level_button(image) is None


def test_open_taps_once_and_returns_new_frame(monkeypatch):
    home = Image.fromarray(cv2.cvtColor(home_image(), cv2.COLOR_BGR2RGB))
    puzzle = Image.new("RGB", home.size, (200,200,200))
    button = level_button.LevelButton(17, (189,1097,342,88))

    class Native:
        taps = []
        def capture(self):
            return puzzle if self.taps else home
        def capture_fresh(self, previous, timeout):
            return puzzle
        def tap(self, frame, point):
            self.taps.append(point)

    monkeypatch.setattr(runner, "detect_level_button", lambda image, **k:
                        button if image[0,0,0] < 100 else None)
    monkeypatch.setattr(runner.time, "sleep", lambda seconds: None)
    native = Native()
    frame, level = runner.open_level_if_visible(native, home, guard=lambda: None)
    assert native.taps == [button.center]
    assert frame is puzzle
    assert level == 17



def test_completion_requires_both_labels():
    from unittest.mock import patch

    pixels = np.zeros((1561, 720, 3), dtype=np.uint8)
    pixels[300:390:5, 150:570] = 255
    pixels[1235:1260:5, 260:460] = 255
    frame = Image.fromarray(pixels)
    with patch.object(runner, "resolve_tesseract_cmd", return_value="tesseract"), \
         patch.object(runner.pytesseract, "image_to_string",
                      side_effect=["TAP TO SKIP", "LEVEL 17\nCOMPLETE",
                                   "TAP TO SKIP", "LEVEL 17", "CONTINUE"]):
        assert runner.completion_level(frame) == 17
        assert runner.completion_level(frame) is None
        assert runner.completion_level(frame) is None


def test_skip_once_and_require_sequential_level():
    from unittest.mock import Mock, patch

    native = Mock()
    frame = Image.new("RGB", (720, 1561))
    native.capture.return_value = frame
    with patch.object(runner, "completion_level", side_effect=[17, None]), \
         patch.object(runner, "pil_to_bgr", return_value=None), \
         patch.object(runner, "detect_level_button", side_effect=[
             level_button.LevelButton(18, (180, 1100, 360, 90)),
             level_button.LevelButton(19, (180, 1100, 360, 90)),
         ]):
        assert runner.skip_completion(native, 17, guard=lambda: None) is frame
        assert runner.skip_completion(native, 17, guard=lambda: None) is None
        native.tap.assert_called_once_with(frame, (360, 1249))


def test_open_retries_transient_missing_button(monkeypatch):
    from unittest.mock import Mock
    home = Image.new("RGB", (720, 1561), (30, 30, 30))
    fading = Image.new("RGB", home.size, (90, 90, 90))
    puzzle = Image.new("RGB", home.size, (200, 200, 200))
    button = level_button.LevelButton(23, (189, 1097, 342, 88))
    native = Mock()
    native.capture.side_effect = [fading, home, puzzle]
    native.capture_fresh.return_value = puzzle
    monkeypatch.setattr(runner, "detect_level_button",
                        lambda image, **k: button if image[0, 0, 0] == 30 else None)
    monkeypatch.setattr(runner.time, "sleep", lambda seconds: None)
    frame, number = runner.open_level_if_visible(native, home, guard=lambda: None)
    assert number == 23
    assert frame is puzzle
    native.tap.assert_called_once_with(home, button.center)


def test_decorated_home_requires_logo_and_level_label(monkeypatch):
    image = home_image()
    # Interrupt the capsule at the right edge and supply a large white logo.
    cv2.rectangle(image,(475,1080),(550,1130),(20,120,230),-1)
    cv2.putText(image,"WORDSCAPES",(40,325),cv2.FONT_HERSHEY_SIMPLEX,
                2.4,(255,255,255),7)
    monkeypatch.setattr(level_button,"button_outlines",lambda image: [])
    monkeypatch.setattr(level_button,"resolve_tesseract_cmd",lambda *a,**k:"tesseract")
    readings = iter(["W RDSCAPES","LEVEL17"])
    monkeypatch.setattr(level_button.pytesseract,"image_to_string",lambda *a,**k:next(readings))
    result = level_button.detect_level_button(image)
    assert result is not None and result.level == 17
    assert abs(result.center[1]-1141) < 15
    monkeypatch.setattr(level_button.pytesseract,"image_to_string",lambda *a,**k:"SOMETHING ELSE")
    assert level_button.detect_level_button(image) is None


def reward_image():
    pixels = np.full((1561,720,3),(25,80,30),np.uint8)
    cv2.putText(pixels,"LEVEL 32",(260,302),cv2.FONT_HERSHEY_SIMPLEX,1.3,(255,255,255),3)
    cv2.putText(pixels,"COMPLETE",(157,365),cv2.FONT_HERSHEY_SIMPLEX,2.2,(255,255,255),5)
    cv2.rectangle(pixels,(280,1130),(440,1204),(30,60,25),-1)
    for x in (280,440):
        cv2.circle(pixels,(x,1167),37,(30,60,25),-1)
        cv2.ellipse(pixels,(x,1167),(37,37),0,90 if x==280 else -90,
                    270 if x==280 else 90,(255,255,255),3)
    cv2.line(pixels,(280,1130),(440,1130),(255,255,255),3)
    cv2.line(pixels,(280,1204),(440,1204),(255,255,255),3)
    cv2.putText(pixels,"COLLECT",(285,1179),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
    return Image.fromarray(pixels)


def test_collect_requires_numbered_completion(monkeypatch):
    frame = reward_image()
    monkeypatch.setattr(runner,"resolve_tesseract_cmd",lambda *a,**k:"tesseract")
    labels = iter(["COLLECT","LEVEL 32\\nCOMPLETE".replace("\\n","\n")])
    monkeypatch.setattr(runner.pytesseract,"image_to_string",lambda *a,**k:next(labels))
    level,center = runner.collect_completion(frame)
    assert level == 32
    assert abs(center[0]-360)<=2 and abs(center[1]-1167)<=2
    labels = iter(["COLLECT","DAILY GIFT"])
    assert runner.collect_completion(frame) is None


def test_collect_reward_taps_detected_center_and_advances(monkeypatch):
    from unittest.mock import Mock
    frame = reward_image()
    home = Image.new("RGB",frame.size)
    native = Mock()
    native.capture.side_effect = [frame,home]
    monkeypatch.setattr(runner,"completion_level",lambda *a:32)
    monkeypatch.setattr(runner,"collect_completion",lambda *a:(32,(360,1167)))
    monkeypatch.setattr(runner,"detect_level_button",lambda *a,**k:
                        level_button.LevelButton(33,(180,1100,360,90)))
    assert runner.skip_completion(native,32,guard=lambda:None) is home
    native.tap.assert_called_once_with(frame,(360,1167))


def test_transition_uses_verified_answers_not_tile_ocr():
    entry = {"level":39,"answers":["CUE","CUTER","CUTE","TRUE","CUT","RUT"]}
    assert runner.catalog_next_level(entry,{"CUE","CUTER","CUTE","TRUE","CUT","RUT"}) == 40
    assert runner.catalog_next_level(entry,{"CUE","CUTER","CUTE","TRUE","CUT"}) is None
    assert runner.catalog_next_level({"level":39,"answers":[]},set()) is None
