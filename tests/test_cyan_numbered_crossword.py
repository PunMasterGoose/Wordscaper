"""Synthetic blue-fill regression: physical square boundaries, not scenery color."""
from unittest import TestCase
from unittest.mock import Mock, patch
import math
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from wordscaper.vision import red_crossword as red
from wordscaper.device import red_play

CELLS={(0,0),(0,1),(0,2),(1,1),(2,0),(2,1),(2,2)}
TOP={(0,0),(0,1),(0,2)}
BOTTOM={(2,0),(2,1),(2,2)}


def sample(filled=(), *, color=(13,171,228)):
    # Independent abstract seven-cell lattice on a changing cool backdrop.
    w,h=720,1561
    colors=np.linspace((120,175,190),(187,214,232),w).astype(np.uint8)
    im=Image.fromarray(np.tile(colors,(h,1,1)))
    draw=ImageDraw.Draw(im)
    font=ImageFont.truetype("DejaVuSans.ttf",33)
    letters={(0,0):"C",(0,1):"A",(0,2):"T",(1,1):"R",
             (2,0):"T",(2,1):"T",(2,2):"R"}
    for row,col in CELLS:
        x,y=230+69*col,340+69*row
        face=color if (row,col) in filled else (49+col*2,81+row*3,94)
        draw.rounded_rectangle((x,y,x+63,y+63),radius=5,fill=face)
        if (row,col) in filled:
            draw.text((x+32,y+32),letters[(row,col)],font=font,fill="white",anchor="mm")
        elif (row,col)==(1,1):
            # Circular cyan reward may cover the middle but is not a fill.
            draw.ellipse((x+16,y+16,x+47,y+47),fill=color)
    return im


class CyanNumberedTests(TestCase):
    def test_colored_fills_preserve_same_measured_dark_blank_grid(self):
        blank=sample()
        layout=red.red_layout(blank,timed=True)
        self.assertIsNotNone(layout)
        self.assertEqual(layout.occupied_count,7)
        self.assertEqual(sorted(s.length for s in layout.slots),[3,3,3])
        self.assertEqual(red.red_tile_faces(blank,layout),{c:False for c in layout.tiles})
        for color in ((13,171,228),(18,160,211),(32,165,222),(40,123,224)):
            with self.subTest(color=color):
                first=sample(TOP,color=color)
                second=sample(TOP|BOTTOM,color=color)
                detected=red.red_layout(first,timed=False)
                self.assertIsNotNone(detected)
                self.assertEqual(detected.occupied_count,7)
                self.assertEqual(sum(t.filled for t in detected.tiles.values()),3)
                self.assertTrue(red.numbered_palette(first,detected))
                current,faces=red.refresh_red_layout(first,layout,detected)
                self.assertEqual(len(faces),7)
                self.assertEqual(sum(faces.values()),3)
                first_filled=red.red_filled_centers(first,layout.tiles.values())
                self.assertEqual(len(first_filled),3)
                blanks=[t for t in current.tiles.values() if not t.filled]
                self.assertEqual(red.red_filled_centers(first,blanks),set())
                newly=red.red_filled_centers(second,blanks)
                self.assertEqual(len(newly),3)
                self.assertEqual(newly,red.red_filled_centers(second.copy(),blanks))

    def test_broad_cyan_scenery_cannot_confirm_a_word(self):
        layout=red.red_layout(sample(),timed=True)
        solid=Image.new("RGB",(720,1561),(13,171,228))
        self.assertEqual(red.red_filled_centers(solid,layout.tiles.values()),set())
        self.assertEqual(red.red_boxes(solid),[])
        stripe=Image.new("RGB",solid.size,(100,140,160))
        draw=ImageDraw.Draw(stripe)
        # A long horizontal stripe may have two edges but no paired sides.
        t=min(layout.tiles.values(),key=lambda t:t.center[1])
        draw.rectangle((0,t.y,719,t.y+t.height),fill=(13,171,228))
        self.assertEqual(red.red_filled_centers(stripe,layout.tiles.values()),set())
        self.assertEqual(red.red_boxes(stripe),[])

    def test_hidden_heading_blue_palette_infers_exact_catalog_without_dictionary(self):
        im=sample(TOP)
        layout=red.red_layout(im,timed=False)
        entries=[{"level":801,"wheel":"ACRT","answers":["CAT","ART","TAR"]},
                 {"level":802,"wheel":"ACRT","answers":["CAT","ART"]}]
        wheel=[SimpleNamespace(letter=c) for c in "ACRT"]
        lexicon=Mock()
        lexicon.candidates.side_effect=AssertionError("numbered cyan board must use catalog")
        state=red_play.RedPlayState(require_level=True,level_checked=True)
        scan=red_play._bank_scan(state,im,layout,wheel,lexicon,entries,None)
        self.assertEqual(scan.level,801)
        self.assertEqual(scan.bank_status,"matched")
        self.assertEqual(set(scan.bank_answers),{"CAT","ART","TAR"})
        lexicon.candidates.assert_not_called()


    def test_player_confirms_stable_blue_fill_instead_of_retrying_word(self):
        initial=sample()
        after=sample(TOP)
        layout=red.red_layout(initial,timed=True)
        top_y=min(t.center[1] for t in layout.tiles.values())
        targets=tuple(t for t in layout.tiles.values() if t.center[1]==top_y)
        wheel=[SimpleNamespace(letter=ch,center=(360+150*math.cos(i*math.tau/4),
                   1150+150*math.sin(i*math.tau/4))) for i,ch in enumerate("ACRT")]
        entries=[{"level":801,"wheel":"ACRT","answers":["CAT","ART","TAR"]}]
        scan=red.RedScan("ACRT",("___",),[red.RedCandidate("CAT",targets,"___",preferred=True)],
                         [],801,"matched",("CAT","ART","TAR"))
        native=Mock()
        native.capture.return_value=initial
        native.capture_fresh.side_effect=[after,after.copy()]
        native.swipe_points.return_value="match"
        state=red_play.RedPlayState(level=801,require_level=True,level_checked=True)
        with patch.object(red_play,"detect_wheel_letters",return_value=wheel), \
             patch.object(red_play,"scan_red_candidates",return_value=scan):
            progress,_=red_play.play_red_crossword(native,initial,layout,state,
                guard=lambda:None,tesseract_cmd=None,to_bgr=np.asarray,
                same_surface=lambda *args:True,build_path=lambda w,wh:w,
                lexicon=Mock(),entries=entries,batch_limit=1)
        self.assertTrue(progress)
        self.assertEqual(state.confirmed,{"CAT"})
        self.assertEqual(state.attempts,{"CAT":1})
        native.swipe_points.assert_called_once()
        self.assertEqual(native.capture_fresh.call_count,2)

