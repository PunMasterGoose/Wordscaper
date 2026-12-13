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
