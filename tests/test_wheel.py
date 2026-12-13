import cv2
import numpy as np

from wordscaper.vision.wheel import _read_glyph_batch


def test_batch_wheel_ocr_uses_one_tesseract_process(monkeypatch):
    image = np.full((700, 720, 3), 235, dtype=np.uint8)
    boxes = [
        (210, 430, 80, 86),  # G
        (410, 430, 65, 84),  # H
        (470, 260, 58, 87),  # S
        (180, 260, 63, 85),  # T
        (352, 150, 15, 84),  # narrow I, recognized geometrically
    ]
    for (x, y, width, height), letter in zip(boxes, "GHSTI"):
        if letter == "I":
            cv2.rectangle(image, (x + 6, y + 3), (x + 9, y + height - 3), (0, 0, 0), -1)
        else:
            cv2.putText(
                image, letter, (x + 2, y + height - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 5, cv2.LINE_AA,
            )

    calls = []

    def fake_image_to_data(sheet, *, config, output_type):
        calls.append((sheet.copy(), config, output_type))
        return {
            "text": ["G", "H", "S", "T"],
            "conf": ["91", "92", "73", "92"],
            "top": ["10", "168", "326", "484"],
        }

    monkeypatch.setattr(
        "wordscaper.vision.wheel.pytesseract.image_to_data",
        fake_image_to_data,
    )

    result = _read_glyph_batch(image, boxes)

    assert result == [
        ("G", 91.0),
        ("H", 92.0),
        ("S", 73.0),
        ("T", 92.0),
        ("I", 95.0),
    ]
    assert len(calls) == 1
    assert calls[0][1].startswith("--psm 6")
    assert calls[0][0].shape[0] == 4 * 140 + 3 * 18


def test_wheel_detector_compares_second_center_when_first_finds_only_three(monkeypatch):
    import wordscaper.vision.wheel as wheel_module

    image = np.full((1561, 720, 3), 200, dtype=np.uint8)
    calls = []

    def fake_components(source, *, center_y_ratio):
        calls.append(center_y_ratio)
        count = 3 if center_y_ratio == 0.755 else 5
        return [(index * 50, 500, 30, 80) for index in range(count)]

    def fake_batch(source, boxes):
        letters = "AST" if len(boxes) == 3 else "GHOST"
        return [(letter, 90.0) for letter in letters]

    monkeypatch.setattr(
        wheel_module, "resolve_tesseract_cmd", lambda *args, **kwargs: "tesseract"
    )
    monkeypatch.setattr(wheel_module, "_letter_components", fake_components)
    monkeypatch.setattr(wheel_module, "_read_glyph_batch", fake_batch)

    result = wheel_module.detect_wheel_letters(image)

    assert calls == [0.755, 0.72]
    assert "".join(item.letter for item in result) == "GHOST"

