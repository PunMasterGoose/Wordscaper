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


def test_wordsmith_duel_selects_play_later_not_start(monkeypatch):
    frame = Image.new("RGB", (720, 1561))
    lines = [
        ("WORDSMITH DUEL", 360, 337, 0),
        ("PLAY LATER", 215, 1107, 96),
        ("START", 508, 1103, 96),
    ]
    monkeypatch.setattr(popups, "_lines", Mock(side_effect=[lines, []]))
    monkeypatch.setattr(popups, "resolve_tesseract_cmd", lambda *a, **k: "tesseract")
    target = popups.detect_popup(frame)
    assert target == popups.Target("PLAY LATER", (215, 1107))


def test_play_later_requires_wordsmith_duel_context(monkeypatch):
    frame = Image.new("RGB", (720, 1561))
    lines = [
        ("SPECIAL OFFER", 360, 337, 90),
        ("PLAY LATER", 215, 1107, 96),
        ("START", 508, 1103, 96),
    ]
    monkeypatch.setattr(popups, "_lines", Mock(side_effect=[lines, []]))
    monkeypatch.setattr(popups, "resolve_tesseract_cmd", lambda *a, **k: "tesseract")
    assert popups.detect_popup(frame) is None


def test_wordsmith_duel_does_not_tap_start_when_play_later_missing(monkeypatch):
    frame = Image.new("RGB", (720, 1561))
    lines = [
        ("WORDSMITH DUEL", 360, 337, 0),
        ("START", 508, 1103, 96),
    ]
    monkeypatch.setattr(popups, "_lines", Mock(side_effect=[lines, []]))
    monkeypatch.setattr(popups, "resolve_tesseract_cmd", lambda *a, **k: "tesseract")
    assert popups.detect_popup(frame) is None


def test_clear_wordsmith_duel_taps_play_later_and_rescans():
    first = Image.new("RGB", (720, 1561))
    confirmed, after = first.copy(), first.copy()
    target = popups.Target("PLAY LATER", (215, 1107))
    native = Mock()
    native.capture_fresh.side_effect = [confirmed, after]
    with (
        patch.object(popups, "detect_popup", side_effect=[target, target, None]),
        patch.object(popups.time, "sleep"),
    ):
        assert popups.clear_popups(native, first, guard=lambda: None) is after
    native.tap.assert_called_once_with(confirmed, target.center)
