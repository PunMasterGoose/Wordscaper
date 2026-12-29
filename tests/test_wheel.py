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

    def fake_image_to_data(sheet, *, config, output_type, timeout):
        assert 0 < timeout <= 4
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

def test_wheel_text_polarity_follows_disc_background():
    from wordscaper.vision.wheel import _wheel_text_polarity

    pale = np.full((1561, 720), 215, dtype=np.uint8)
    dark = np.full((1561, 720), 45, dtype=np.uint8)

    assert _wheel_text_polarity(pale, 0.72) == "dark"
    assert _wheel_text_polarity(dark, 0.72) == "bright"


def test_pale_wheel_uses_only_dark_glyph_components():
    from wordscaper.vision.wheel import _letter_components

    height, width = 1561, 720
    image = np.full((height, width, 3), (50, 90, 40), dtype=np.uint8)
    cv2.ellipse(
        image,
        (360, int(height * 0.72)),
        (int(width * 0.29), int(height * 0.145)),
        0, 0, 360, (215, 220, 215), -1,
    )
    cv2.circle(image, (360, int(height * 0.72)), 22, (110, 110, 110), -1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for letter, origin in [
        ("I", (345, 980)),
        ("T", (185, 1100)),
        ("S", (470, 1100)),
        ("G", (230, 1280)),
        ("H", (410, 1280)),
    ]:
        cv2.putText(image, letter, origin, font, 2.7, (0, 0, 0), 8, cv2.LINE_AA)

    # Bright streaks in the translucent disc resemble letters under the
    # opposite threshold polarity, but must not be counted as wheel glyphs.
    cv2.line(image, (410, 1130), (485, 1210), (245, 245, 245), 4, cv2.LINE_AA)
    cv2.line(image, (340, 1250), (390, 1330), (245, 245, 245), 4, cv2.LINE_AA)

    boxes = _letter_components(image, center_y_ratio=0.72)

    assert len(boxes) == 5

def test_wheel_detector_checks_banner_free_position(monkeypatch):
    import wordscaper.vision.wheel as wheel_module
    image = np.full((1561, 720, 3), 200, dtype=np.uint8)
    calls = []

    def fake_components(source, *, center_y_ratio):
        calls.append(center_y_ratio)
        count = 5 if center_y_ratio == 0.79 else 3
        return [(index * 50, 500, 30, 80) for index in range(count)]

    def fake_batch(source, boxes):
        return [(letter, 90.0) for letter in ("GHIST" if len(boxes) == 5 else "GST")]

    monkeypatch.setattr(wheel_module, "resolve_tesseract_cmd", lambda *a, **k: "tesseract")
    monkeypatch.setattr(wheel_module, "_letter_components", fake_components)
    monkeypatch.setattr(wheel_module, "_read_glyph_batch", fake_batch)

    result = wheel_module.detect_wheel_letters(image)
    assert calls == [0.755, 0.72, 0.79]
    assert "".join(item.letter for item in result) == "GHIST"



def test_wide_wheel_glyph_is_not_dropped():
    from wordscaper.vision.wheel import _letter_components
    image = np.full((1561,720,3),210,np.uint8)
    # Width 115 px exceeds the previous 100.8 px limit.
    pts = np.array([(158,1030),(177,1030),(193,1095),(207,1048),
                    (222,1048),(238,1095),(254,1030),(273,1030),
                    (248,1115),(230,1115),(215,1071),(200,1115),(182,1115)])
    cv2.fillPoly(image,[pts],(0,0,0))
    boxes = _letter_components(image,center_y_ratio=.72)
    assert any(w >= 110 and abs(x+w/2-215)<10 for x,y,w,h in boxes)



def test_batch_missing_row_keeps_other_glyph_coordinates(monkeypatch):
    import wordscaper.vision.wheel as wheel
    image = np.full((700,720,3),235,np.uint8)
    boxes = [(100+110*i,250,65,85) for i in range(4)]
    for x,y,w,h in boxes:
        image[y+5:y+h-5,x+5:x+w-5] = 0
    monkeypatch.setattr(wheel.pytesseract,"image_to_data",lambda *a,**k:{
        "text":["G","S","T"],"conf":["90","92","93"],"top":["10","326","484"],
    })
    assert wheel._read_glyph_batch(image,boxes) == [
        ("G",90.0),None,("S",92.0),("T",93.0),
    ]


def test_overlapping_wheel_masks_retry_only_missing_letter(monkeypatch):
    import wordscaper.vision.wheel as wheel
    from unittest.mock import Mock

    image = np.full((1561,720,3),200,np.uint8)
    boxes = [(50+i*75,1000,60,80) for i in range(5)]
    batch = Mock(return_value=[("G",90.0),None,("O",90.0),("S",90.0),("T",90.0)])
    single = Mock(return_value=("H",90.0))
    monkeypatch.setattr(wheel,"resolve_tesseract_cmd",lambda *a,**k:"tesseract")
    monkeypatch.setattr(wheel,"_letter_components",lambda *a,**k:boxes)
    monkeypatch.setattr(wheel,"_read_glyph_batch",batch)
    monkeypatch.setattr(wheel,"_read_single_glyph",single)
    found = wheel.detect_wheel_letters(image)
    assert "".join(g.letter for g in found) == "GHOST"
    assert batch.call_count == 1
    single.assert_called_once_with(image,boxes[1])


def test_exact_wheel_cache_retains_only_unchanged_roi(monkeypatch):
    import wordscaper.vision.wheel as wheel
    from unittest.mock import Mock
    image = np.full((1561,720,3),200,np.uint8)
    boxes = [(50+i*75,1000,60,80) for i in range(5)]
    batch = Mock(return_value=[(c,91.0) for c in "GHOST"])
    monkeypatch.setattr(wheel,"resolve_tesseract_cmd",lambda *a,**k:"tesseract")
    monkeypatch.setattr(wheel,"_letter_components",lambda *a,**k:boxes)
    monkeypatch.setattr(wheel,"_read_glyph_batch",batch)
    cache = wheel.WheelReadCache()
    first = wheel.detect_wheel_letters(image,cache=cache)
    assert batch.call_count == 1
    # Outside the entire possible wheel region, a new animation is irrelevant.
    image[50,50] = 0
    assert wheel.detect_wheel_letters(image,cache=cache) == first
    assert batch.call_count == 1
    image[700+400,360] = 0
    wheel.detect_wheel_letters(image,cache=cache)
    assert batch.call_count == 2


def test_single_glyph_stops_after_two_strong_independent_votes(monkeypatch):
    import wordscaper.vision.wheel as wheel
    from unittest.mock import Mock
    image = np.full((1561,720,3),220,np.uint8)
    box = (210,1100,65,85)
    image[1110:1170,222:260] = 0
    read = Mock(return_value={"text":["E"],"conf":["92"]})
    monkeypatch.setattr(wheel.pytesseract,"image_to_data",read)
    assert wheel._read_single_glyph(image,box) == ("E",92.0)
    assert read.call_count == 2
    assert "--psm 10" in read.call_args_list[0].kwargs["config"]
    assert "--psm 13" in read.call_args_list[1].kwargs["config"]
    read.reset_mock()
    read.side_effect = [{"text":[c],"conf":["90"]} for c in "EFEE"]
    assert wheel._read_single_glyph(image,box)[0] == "E"
    assert read.call_count == 4


def test_compact_wind_wheel_keeps_both_vertical_letters():
    from wordscaper.vision.wheel import _letter_components, valid_wheel_ring
    frame = np.full((1561,720,3), 215, np.uint8)
    expected = [(360,1058),(256,1121),(466,1121),(256,1241),(466,1241),(360,1301)]
    for x,y in expected:
        cv2.rectangle(frame,(x-15,y-27),(x+15,y+27),(20,20,20),-1)
    boxes = _letter_components(frame, center_y_ratio=.755)
    centers = [(x+w//2,y+h//2) for x,y,w,h in boxes]
    assert len(centers) == 6 and valid_wheel_ring(centers, frame.shape)
    assert all(any(abs(x-a)<=2 and abs(y-b)<=2 for a,b in centers) for x,y in expected)
