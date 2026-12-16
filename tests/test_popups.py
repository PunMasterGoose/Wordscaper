from unittest.mock import Mock, patch

from PIL import Image

from wordscaper.vision import popups


def test_dismissal_rules():
    frame = Image.new("RGB", (720, 1561))
    for heading, label, expected in [
        ("SPECIAL OFFER", "NO THANKS", True),
        ("PRIVACY", "NO THANKS", False),
        ("LEVEL 19", "CONTINUE", False),
        ("EVENT ENDED", "CONTINUE", True),
        ("DAILY GIFT", "PICK FOR ME", False),
        ("SPECIAL OFFER", "CLAIM", False),
        ("SPECIAL OFFER", "WATCH AD", False),
        ("CONFIRM PURCHASE", "NOT NOW", False),
    ]:
        lines = [(heading, 360, 450, 90), (label, 360, 900, 95)]
        with patch.object(popups, "_lines", side_effect=[lines, []]), \
             patch.object(popups, "resolve_tesseract_cmd", return_value="tesseract"):
            assert bool(popups.detect_popup(frame)) == expected


def test_only_stable_controls_are_tapped():
    first = Image.new("RGB", (720, 1561))
    second, final = first.copy(), first.copy()
    hit = popups.Target("X", (635, 405))
    native = Mock()
    native.capture_fresh.side_effect = [second, final]
    with patch.object(popups, "detect_popup", side_effect=[hit, hit, None]), \
         patch.object(popups.time, "sleep"):
        assert popups.clear_popups(native, first, guard=lambda: None) is final
    native.tap.assert_called_once_with(second, hit.center)
    native.reset_mock()
    native.capture_fresh.side_effect = [second]
    with patch.object(popups, "detect_popup", side_effect=[hit, None]):
        assert popups.clear_popups(native, first, guard=lambda: None) is second
    native.tap.assert_not_called()


def test_persistent_close_does_not_loop():
    frame = Image.new("RGB", (720, 1561))
    hit = popups.Target("CLOSE", (360, 1010))
    native = Mock()
    native.capture_fresh.side_effect = [frame.copy(), frame.copy()]
    with patch.object(popups, "detect_popup", return_value=hit), patch.object(popups.time, "sleep"):
        try:
            popups.clear_popups(native, frame, guard=lambda: None)
        except ValueError as exc:
            assert "still visible" in str(exc)
        else:
            raise AssertionError("Expected a stop on a stuck popup")
    native.tap.assert_called_once()



def _circled_x(frame, center, diameter, *, ring=True, cross=True):
    from PIL import ImageDraw

    x, y = center
    r = diameter // 2
    draw = ImageDraw.Draw(frame)
    if ring:
        draw.ellipse((x-r, y-r, x+r, y+r), fill=(44, 59, 75),
                     outline="white", width=max(2, round(diameter*.035)))
    if cross:
        d = round(r*.39)
        stroke = max(3, round(diameter*.12))
        for direction in (-1, 1):
            draw.line((x-d,y-direction*d,x+d,y+direction*d), fill="white", width=stroke)
        for a in (-1, 1):
            for b in (-1, 1):
                cx, cy = x+a*d, y+b*d
                k = stroke//2
                draw.ellipse((cx-k, cy-k, cx+k, cy+k), fill="white")


def test_circled_x_anywhere_and_scaled():
    for center, diameter in [((52,52),65), ((360,1300),76),
                             ((650,220),92), ((75,770),50),
                             ((615,1460),125), ((360,750),76)]:
        frame = Image.new("RGB", (720,1561), (33,38,32))
        _circled_x(frame, center, diameter)
        hit = popups.detect_circled_close(frame)
        assert hit is not None, (center, diameter)
        assert hit.label == "CIRCLED X"
        assert max(abs(a-b) for a,b in zip(hit.center, center)) <= 5


def test_circled_x_rejects_partial_or_ambiguous_shapes():
    for ring, cross in [(True, False), (False, True)]:
        frame = Image.new("RGB", (720,1561), (33,38,32))
        _circled_x(frame, (360,1300), 76, ring=ring, cross=cross)
        assert popups.detect_circled_close(frame) is None
    frame = Image.new("RGB", (720,1561), (33,38,32))
    _circled_x(frame, (60,60), 76)
    _circled_x(frame, (360,1300), 76)
    assert popups.detect_circled_close(frame) is None


def test_circled_x_does_not_require_heading_but_respects_block_policy():
    frame = Image.new("RGB", (720,1561), (33,38,32))
    _circled_x(frame, (360,1300), 76)
    for heading, expected in [("WELCOME OFFER", True), ("", True), ("CONFIRM PURCHASE", False)]:
        lines = [(heading, 360, 240, 95)] if heading else []
        with patch.object(popups, "_lines", side_effect=[lines, []]), \
             patch.object(popups, "resolve_tesseract_cmd", return_value="tesseract"):
            assert bool(popups.detect_popup(frame)) == expected


def test_circled_x_multiple_successive_popups_at_different_positions():
    frames = [Image.new("RGB", (720,1561)) for _ in range(5)]
    first = popups.Target("CIRCLED X", (360,1300))
    second = popups.Target("CIRCLED X", (650,100))
    native = Mock()
    native.capture_fresh.side_effect = frames[1:]
    with patch.object(popups, "detect_popup", side_effect=[first, first, second, second, None]), \
         patch.object(popups.time, "sleep"):
        assert popups.clear_popups(native, frames[0], guard=lambda: None) is frames[4]
    assert native.tap.call_count == 2


def test_circled_x_rejects_nested_target_and_extra_strokes():
    from PIL import ImageDraw
    im=Image.new("RGB",(720,1561),(33,38,32))
    center=(69,1140)
    _circled_x(im,center,100)
    d=ImageDraw.Draw(im)
    x,y=center
    d.ellipse((x-24,y-24,x+24,y+24),outline="white",width=5)
    assert popups.detect_circled_close(im) is None


def test_persistent_local_icon_does_not_rearm_when_background_changes():
    from PIL import ImageDraw
    frame=Image.new("RGB",(720,1561),(33,38,32))
    first=popups.Target("CIRCLED X",(69,1140))
    second=popups.Target("CIRCLED X",(360,1300))
    _circled_x(frame,first.center,76)
    state=popups.PopupRetryState()
    state.remember(frame,first)
    changed=frame.copy()
    ImageDraw.Draw(changed).rectangle((200,0,719,800),fill="orange")
    _circled_x(changed,second.center,76)
    assert state.ignore(changed,first)
    assert not state.ignore(changed,second)
    assert not state.unchanged(changed)
