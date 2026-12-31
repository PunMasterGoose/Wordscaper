"""Navigation acceleration must not reuse tap positions or expired OCR."""
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from wordscaper.vision import navigation_ocr as ocr, results
from wordscaper.vision.navigation_diagnostics import (
    capture_navigation, monitor_navigation, navigation_phase)


class NavigationOCRTests(TestCase):
    def setUp(self):
        ocr._cache.clear()
        self.addCleanup(ocr._cache.clear)

    def test_exact_mask_cache_and_changed_digit(self):
        mask = np.zeros((30,100),bool)
        mask[3:26,3:96:4] = True
        changed = mask.copy()
        changed[10,23] = not changed[10,23]
        with patch.object(ocr.subprocess, "run", side_effect=[
                subprocess.CompletedProcess([],0, b"LEVEL 204"),
                subprocess.CompletedProcess([],0, b"LEVEL 205")]) as run:
            self.assertEqual(results._ocr(mask,"tess",psm=7),"LEVEL204")
            self.assertEqual(results._ocr(mask.copy(),"tess",psm=7),"LEVEL204")
            self.assertEqual(results._ocr(changed,"tess",psm=7),"LEVEL205")
            self.assertEqual(run.call_count,2)
            self.assertIn("OMP_THREAD_LIMIT",run.call_args.kwargs["env"])

    def test_error_not_cached_and_parameters_are_isolated(self):
        def success(*args, **kwargs):
            return subprocess.CompletedProcess([],0,b"text")
        with patch.object(ocr.subprocess,"run",side_effect=[
                subprocess.TimeoutExpired("tess",3),success(),success(),success()]) as run:
            self.assertIsNone(ocr.read_navigation_ocr("tess",b"pixels",psm=7))
            self.assertEqual(ocr.read_navigation_ocr("tess",b"pixels",psm=7),b"text")
            self.assertEqual(ocr.read_navigation_ocr("tess",b"pixels",psm=7),b"text")
            self.assertEqual(ocr.read_navigation_ocr("tess",b"pixels",psm=6),b"text")
            self.assertEqual(ocr.read_navigation_ocr("tess",b"pixels",psm=6,tsv=True),b"text")
            self.assertEqual(run.call_count,4)

    def test_expiration_and_bound(self):
        with patch.object(ocr.subprocess,"run",return_value=subprocess.CompletedProcess([],0,b"")), \
                patch.object(ocr.time,"monotonic",return_value=0.0) as now, \
                patch.object(ocr,"_CACHE_LIMIT",2):
            for value in (b"a",b"b",b"c"):
                ocr.read_navigation_ocr("tess",value,psm=7)
            self.assertEqual(len(ocr._cache),2)
            now.return_value=16.0
            with patch.object(ocr.subprocess,"run",return_value=subprocess.CompletedProcess([],0,b"new")) as run:
                self.assertEqual(ocr.read_navigation_ocr("tess",b"c",psm=7),b"new")
                run.assert_called_once()

    def test_live_diagnostic_available_while_detector_is_running(self):
        with TemporaryDirectory() as temp, monitor_navigation(Path(temp)):
            frame=Image.new("RGB",(80,160),(12,34,56))
            capture_navigation(frame)
            with navigation_phase("LEVEL button"):
                root=Path(temp)
                self.assertEqual(Image.open(root/"navigation_live.png").getpixel((0,0)),(12,34,56))
                state=json.loads((root/"navigation_timing.json").read_text())
                self.assertEqual(state["phase"],"LEVEL button")
                self.assertTrue(state["running"])
            state=json.loads((root/"navigation_timing.json").read_text())
            self.assertFalse(state["running"])
            self.assertIsInstance(state["elapsed_seconds"],float)


def test_packed_close_scan_all_byte_offsets_and_ambiguity():
    from PIL import ImageDraw
    from wordscaper.vision.popups import detect_circled_close

    def screen(*centers):
        frame = Image.new("RGB",(480,960),"#192043")
        draw = ImageDraw.Draw(frame)
        for x in centers:
            draw.ellipse((x-26,174,x+26,226),outline="white",width=3)
            for sign in (-1,1):
                draw.line((x-12,200+sign*12,x+12,200-sign*12),fill="white",width=4)
        return frame

    for x in (*range(41,49),450):
        target = detect_circled_close(screen(x))
        assert target.label=="CIRCLED X"
        assert abs(target.center[0]-x)<=1 and abs(target.center[1]-200)<=1
    assert detect_circled_close(screen(41,450)) is None
    assert detect_circled_close(screen()) is None
