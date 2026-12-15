from types import SimpleNamespace
from PIL import Image
from wordscaper.vision import special
from wordscaper.solver.lexicon import Lexicon
import math


def test_word_drop_screen_requires_specific_heading(monkeypatch):
    image = Image.new("RGB", (709,1536))
    monkeypatch.setattr(special, "resolve_tesseract_cmd", lambda *a, **k: "tesseract")
    monkeypatch.setattr(special, "_read", lambda *a, **k: "SWORDSLEFT")
    assert special.word_drop_count(image) == 5
    monkeypatch.setattr(special, "_read", lambda *a, **k: "LEVEL23")
    assert special.word_drop_count(image) is None


def test_word_drop_entry_requires_both_labels(monkeypatch):
    image = Image.new("RGB", (709,1536))
    monkeypatch.setattr(special, "resolve_tesseract_cmd", lambda *a, **k: "tesseract")
    values = iter(["SPECIALPUZZLE","WORDDROP"])
    monkeypatch.setattr(special, "_read", lambda *a, **k: next(values))
    assert special.word_drop_entry(image) == (354,1129)


def test_word_drop_wheel_and_candidates():
    frame = Image.new("RGB", (709,1536))
    wheel = [SimpleNamespace(center=(354+165*math.cos(i*2*math.pi/7),
                                     1105+165*math.sin(i*2*math.pi/7)))
             for i in range(7)]
    assert special.valid_drop_wheel(wheel, frame)
    assert not special.valid_drop_wheel(wheel[:-1], frame)
    lexicon = Lexicon(["PIRATES","PARTIES","PASTE","PAPER","PIE"])
    assert special.drop_candidates(lexicon,"AEIPRST",{"PARTIES":2}, {"PIE"}) == [
        "PARTIES","PIRATES","PASTE"
    ]


def test_drop_wheel_matches_fresh_expected_letters():
    frame = Image.new("RGB", (709,1536))
    wheel = [
        SimpleNamespace(
            letter=letter,
            center=(354+165*math.cos(i*2*math.pi/7),
                    1105+165*math.sin(i*2*math.pi/7)),
        )
        for i,letter in enumerate("MSPEATR")
    ]
    assert special.drop_wheel_matches(wheel, frame, "AEMPRST")
    assert not special.drop_wheel_matches(wheel, frame, "AEMPRSU")
    assert not special.drop_wheel_matches(wheel[:-1], frame, "AEMPRST")


def test_drop_attempts_persist_until_new_round():
    s = special.DropSession()
    s.active = True
    s.observe("AEIPRST", 5)
    s.attempted.add("PIRATES")
    s.observe("AEIPRST", 4)
    assert s.active
    assert s.attempted == {"PIRATES"}
    s.observe("AEIPRST", 5)
    assert s.active
    assert not s.attempted


def test_drop_session_reset_releases_special_mode():
    s = special.DropSession(active=True, letters="AEIPRST", count=3)
    s.attempted.add("SPERM")
    s.reset()
    assert not s.active
    assert s.letters == ""
    assert s.count is None
    assert not s.attempted


def test_word_drop_probe_stays_armed_without_color_hints():
    active = special.DropSession(active=True)
    inactive = special.DropSession()
    assert special.should_probe_word_drop(active, False, 0, False)
    assert special.should_probe_word_drop(inactive, True, 0, False)
    assert special.should_probe_word_drop(inactive, False, 1, False)
    assert special.should_probe_word_drop(inactive, False, 0, True)
    assert not special.should_probe_word_drop(inactive, False, 0, False)


def test_dark_drop_wheel_uses_isolated_glyphs(monkeypatch):
    import cv2
    import numpy as np
    from PIL import Image
    image = np.full((1536,709,3), 25, np.uint8)
    for i in range(7):
        x = round(354+165*math.cos(i*2*math.pi/7))
        y = round(1105+165*math.sin(i*2*math.pi/7))
        cv2.rectangle(image,(x-22,y-32),(x+22,y+32),(255,255,255),-1)
    monkeypatch.setattr(special, "resolve_tesseract_cmd", lambda *a, **k: "tesseract")
    monkeypatch.setattr(special.pytesseract, "image_to_string", lambda *a, **k: "A")
    wheel = special.read_drop_wheel(Image.fromarray(image))
    assert len(wheel) == 7
    assert all(g.letter == "A" for g in wheel)


def test_word_drop_ocr_config_is_windows_shlex_safe(monkeypatch):
    import shlex
    from PIL import ImageDraw

    frame = Image.new("RGB", (709, 1536))
    draw = ImageDraw.Draw(frame)
    draw.rectangle((280, 215, 390, 225), fill="white")

    def fake_ocr(image, *, config):
        tokens = shlex.split(config, posix=False)
        assert len(tokens) == 4
        assert tokens[:3] == ["--psm", "7", "-c"]
        assert tokens[3].startswith("tessedit_char_whitelist=")
        assert '"' not in tokens[3]
        return "5 WORDS LEFT"

    monkeypatch.setattr(special, "resolve_tesseract_cmd", lambda *a, **k: "tesseract")
    monkeypatch.setattr(special.pytesseract, "image_to_string", fake_ocr)
    assert special.word_drop_count(frame) == 5


def test_scenery_colors_alone_are_not_special_screen_hints():
    from PIL import ImageDraw
    frame = Image.new("RGB", (709,1536), (30,80,30))
    assert special.special_screen_hints(frame) == (False,False)
    draw = ImageDraw.Draw(frame)
    draw.rectangle((105,210,605,243),fill=(205,117,48))
    assert special.special_screen_hints(frame) == (False,False)
    draw.rectangle((195,1167,515,1215),fill=(0,200,80))
    assert special.special_screen_hints(frame) == (False,False)


def test_word_drop_entry_recognizes_raised_button(monkeypatch):
    from PIL import ImageDraw
    frame = Image.new("RGB",(720,1561),(40,90,40))
    ImageDraw.Draw(frame).rectangle((230,1140,490,1186),fill=(16,222,103))
    assert not special.special_screen_hints(frame)[1]  # green fill alone is not a control
    monkeypatch.setattr(special,"resolve_tesseract_cmd",lambda *a,**k:"tesseract")
    def read(frame,bounds,cmd,**kwargs):
        assert kwargs["white_only"]
        return {(.29,.685,.71,.717):"SPECIALPUZZLE",
                (.32,.73,.69,.76):"WORDDROP"}.get(bounds,"")
    monkeypatch.setattr(special,"_read",read)
    assert special.word_drop_entry(frame) == (360,1094)


def test_raised_button_requires_both_labels(monkeypatch):
    frame = Image.new("RGB",(720,1561),(40,90,40))
    monkeypatch.setattr(special,"resolve_tesseract_cmd",lambda *a,**k:"tesseract")
    monkeypatch.setattr(special,"_read",lambda *a,**k:"WORDDROP")
    assert special.word_drop_entry(frame) is None


def test_live_entrance_box_moves_with_button():
    import cv2
    import numpy as np
    for y in (1048,1099,1140):
        image = np.zeros((1561,720,3),np.uint8)
        cv2.rectangle(image,(190,y),(530,y+82),(0,220,105),-1)
        cv2.rectangle(image,(231,y+82),(489,y+137),(0,220,105),-1)
        boxes = special.entry_button_boxes(Image.fromarray(image))
        assert len(boxes) == 1
        assert abs(boxes[0][1]-y) <= 1


def test_word_drop_rechecks_transient_animation(monkeypatch):
    from unittest.mock import Mock
    from wordscaper.device import runner
    frame = Image.new("RGB",(720,1561))
    native = Mock()
    native.capture_fresh.return_value = frame
    monkeypatch.setattr(runner,"word_drop_entry",Mock(side_effect=[None,None,(360,1143)]))
    monkeypatch.setattr(runner.time,"sleep",lambda *a:None)
    assert runner.open_word_drop(native,frame,(360,1142),guard=lambda:None)
    native.tap.assert_called_once_with(frame,(360,1143))


def test_word_drop_never_taps_unverified_entrance(monkeypatch):
    from unittest.mock import Mock
    from wordscaper.device import runner
    frame = Image.new("RGB",(720,1561))
    native = Mock()
    native.capture_fresh.return_value = frame
    monkeypatch.setattr(runner,"word_drop_entry",lambda *a:None)
    monkeypatch.setattr(runner.time,"sleep",lambda *a:None)
    assert not runner.open_word_drop(native,frame,(360,1142),guard=lambda:None)
    native.tap.assert_not_called()


def test_word_drop_counter_lower_position(monkeypatch):
    frame = Image.new("RGB",(720,1561))
    monkeypatch.setattr(special,"resolve_tesseract_cmd",lambda *a,**k:"tesseract")
    monkeypatch.setattr(special,"_read",lambda frame,bounds,*a,**k:
                        "5WORDSLEFT" if bounds == (.30,.14,.70,.165) else "")
    assert special.word_drop_count(frame) == 5


def test_word_drop_lower_wheel_has_all_seven_glyphs(monkeypatch):
    import cv2
    import numpy as np
    image = np.full((1561,720,3),25,np.uint8)
    centers = [(359,1010),(228,1077),(492,1077),(197,1219),
               (523,1219),(287,1333),(434,1333)]
    for x,y in centers:
        cv2.rectangle(image,(x-22,y-32),(x+22,y+32),(255,255,255),-1)
    monkeypatch.setattr(special,"resolve_tesseract_cmd",lambda *a,**k:"tesseract")
    monkeypatch.setattr(special.pytesseract,"image_to_string",lambda *a,**k:"A")
    glyphs = special.read_drop_wheel(Image.fromarray(image))
    assert len(glyphs) == 7
    assert special.valid_drop_wheel(glyphs,Image.fromarray(image))


def _run_one_special_routing_scan(tmp_path, *, active, numbered_level, hints):
    """Exercise the actual runner, stopping after its first navigation decision."""
    from threading import Event
    from unittest.mock import Mock, patch
    from wordscaper.device import runner

    frame = Image.new("RGB", (720,1561), (205,117,48))
    dictionary = tmp_path / "dictionary.txt"
    dictionary.write_text("CAT\n", encoding="utf-8")
    args = SimpleNamespace(dictionary=dictionary, answer_bank=None, max_words=0,
                           tesseract_cmd=None, _drop_session_active=active)
    stop = Event()
    native = Mock()
    native.capture.return_value = frame
    hotkeys = Mock()
    hotkeys.wait_to_start.return_value = True

    def bank_first(*args, **kwargs):
        stop.set()
        return True, False, frame

    regular_solver = Mock(side_effect=bank_first)
    with patch.multiple(
        runner, Hotkeys=Mock(return_value=hotkeys),
        DIAGNOSTICS=tmp_path/"diagnostics", load_answer_bank=Mock(return_value=[]),
        detect_circled_close=Mock(return_value=None),
        special_screen_hints=Mock(return_value=hints),
        word_drop_entry=Mock(return_value=None), word_drop_count=Mock(return_value=None),
        completion_level=Mock(return_value=None), detect_level_button=Mock(return_value=None),
        detect_level=Mock(return_value=numbered_level), pil_to_bgr=Mock(return_value=frame),
        clear_popups=Mock(return_value=frame), play_bank_first=regular_solver,
        wait_for_recovery=Mock(side_effect=lambda *a, **k: stop.set()),
    ):
        runner.run_interactive(native, args, stop)
    native.tap.assert_not_called()
    native.swipe_points.assert_not_called()
    return regular_solver, args


def test_regular_levels_are_not_blocked_by_special_colors(tmp_path):
    for hints in [(True, False), (False, True), (True, True)]:
        solver, args = _run_one_special_routing_scan(
            tmp_path, active=False, numbered_level=None, hints=hints,
        )
        solver.assert_called_once()
        assert not args._drop_session_active


def test_numbered_level_releases_stale_word_drop_session(tmp_path):
    solver, args = _run_one_special_routing_scan(
        tmp_path, active=True, numbered_level=42, hints=(True, False),
    )
    solver.assert_called_once()
    assert not args._drop_session_active


def test_unreadable_active_word_drop_still_waits(tmp_path):
    solver, args = _run_one_special_routing_scan(
        tmp_path, active=True, numbered_level=None, hints=(False, False),
    )
    solver.assert_not_called()
    assert args._drop_session_active
