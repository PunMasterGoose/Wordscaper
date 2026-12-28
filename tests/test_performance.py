from types import SimpleNamespace
from unittest.mock import Mock

from PIL import Image
from wordscaper.device.catalog_paths import CatalogPaths
from wordscaper.device.runner import build_wheel_path
from wordscaper.vision import red_crossword as red


def test_prepared_paths_are_exact_and_do_not_reuse_shifted_wheels():
    wheel = [SimpleNamespace(letter=c, center=(i*10, i*20)) for i,c in enumerate("ABBA")]
    cache = CatalogPaths()
    builder = Mock(side_effect=build_wheel_path)
    for _ in range(2):
        cache.prepare(9, wheel, ["ABB", "BAA"], builder)
    assert builder.call_count == 2
    path = cache.take("ABB", wheel, builder)
    assert len(set(path)) == 3
    path.clear()
    assert len(cache.take("ABB", wheel, builder)) == 3
    wheel[0].center = (1,1)
    cache.prepare(9, wheel, ["ABB"], builder)
    assert builder.call_count == 3
    assert cache.take("ABB", wheel, builder) == build_wheel_path("ABB", wheel)
    assert "BAA" not in cache.paths
    cache.prepare(10, wheel, ["ABB"], builder)
    assert builder.call_count == 4


def test_invalid_prediction_does_not_break_current_word():
    wheel = [SimpleNamespace(letter=c,center=(i,0)) for i,c in enumerate("CAT")]
    cache = CatalogPaths()
    cache.prepare(1, wheel, ["DOG","CAT"], build_wheel_path)
    assert set(cache.paths) == {"CAT"}


def test_focused_fill_and_alternate_slot_fallback(monkeypatch):
    frame = Image.new("RGB",(80,80))
    tiles = [SimpleNamespace(center=(x,10)) for x in (10,30,50)]
    check = Mock(side_effect=lambda a,t:t.center == (30,10))
    monkeypatch.setattr(red,"_filled_at",check)
    assert red.red_filled_centers(frame,tiles,focus={(30,10)}) == {(30,10)}
    assert check.call_count == 1
    check.reset_mock()
    assert red.red_filled_centers(frame,tiles,focus={(10,10)}) == {(30,10)}
    assert check.call_count == 3


def test_compact_skip_needs_both_labels_and_targets_the_matching_band(monkeypatch):
    from wordscaper.device import runner
    from PIL import ImageDraw

    frame = Image.new("RGB", (720,1561))
    draw = ImageDraw.Draw(frame)
    draw.rectangle((280,555,430,600), fill="white")
    draw.rectangle((300,1190,419,1201), fill="white")
    monkeypatch.setattr(runner,"resolve_tesseract_cmd",lambda *a,**kw:"test")
    ocr = Mock(side_effect=["TAP TO SKIP", "LEVEL 429 COMPLETE",
                            "TAP TO SKIP", "LEVEL COMPLETE", "CONTINUE"])
    monkeypatch.setattr(runner,"read_navigation_pixels",ocr)
    assert runner._verified_skip(frame,None) == (429,(360,1196))
    assert runner._verified_skip(frame,None) is None
    assert runner._verified_skip(frame,None) is None
