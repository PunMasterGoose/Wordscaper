"""Compact dark-blank and gold-filled numbered boards."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock,patch

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from wordscaper.vision import red_crossword as red


def dark_sample(filled=(), *, header=True):
    # Original synthetic 7-cell grid, compact enough to fall below the
    # old regular detector's .065*width minimum. Vary the scenery and
    # tile brightness together as a translucent dark theme would.
    w,h=720,1561
    gradient=np.linspace((245,217,188),(173,155,219),w).astype(np.uint8)
    frame=Image.fromarray(np.tile(gradient,(h,1,1)))
    d=ImageDraw.Draw(frame)
    cells={(0,0),(0,1),(0,2),(1,1),(2,0),(2,1),(2,2)}
    glyphs={(0,0):"C",(0,1):"A",(0,2):"T",(1,1):"I",
            (2,0):"A",(2,1):"R",(2,2):"C"}
    try:
        font=ImageFont.truetype("DejaVuSans-Bold.ttf",30)
    except OSError:
        font=ImageFont.load_default()
    if header:
        d.text((360,140),"LEVEL 9876",font=font,fill="white",anchor="mm")
    for row,col in cells:
        x,y=244+46*col,300+46*row
        face=(247,168,51) if (row,col) in filled else (99+col*4,86+row*3,93)
        d.rounded_rectangle((x,y,x+41,y+41),radius=4,fill=face)
        if (row,col) in filled:
            d.text((x+21,y+21),glyphs[(row,col)],font=font,fill="white",anchor="mm")
        elif (row,col)==(2,1):
            # Generic reward art in one blank must not become a filled face.
            d.ellipse((x+11,y+11,x+30,y+30),fill=(230,35,40))
            d.ellipse((x+16,y+16,x+25,y+25),fill=(249,177,40))
    return frame


class DarkNumberedTests(TestCase):
    def test_dense_dark_blank_grid_before_first_swipe(self):
        im=dark_sample()
        with patch.object(red,"red_numbered_level",return_value=9876):
            layout=red.red_layout(im,timed=False)
        self.assertIsNotNone(layout)
        self.assertEqual(layout.occupied_count,7)
        self.assertEqual(sorted(s.length for s in layout.slots),[3,3,3])
        self.assertTrue(all(t.width<.065*im.width for t in layout.tiles.values()))
        self.assertTrue(all(not t.filled for t in layout.tiles.values()))
        self.assertEqual(red.red_tile_faces(im,layout),
                         {c:False for c in layout.tiles})

    def test_gold_word_is_verified_without_losing_unfilled_dark_cells(self):
        blank=dark_sample()
        gold=dark_sample({(0,0),(0,1),(0,2)})
        with patch.object(red,"red_numbered_level",return_value=9876):
            layout=red.red_layout(blank,timed=False)
            current=red.red_layout(gold,timed=False)
        self.assertIsNotNone(current)
        self.assertEqual(current.occupied_count,7)
        self.assertEqual(sum(t.filled for t in current.tiles.values()),3)
        refreshed,faces=red.refresh_red_layout(gold,layout,current)
        self.assertIsNotNone(refreshed)
        self.assertEqual(len(faces),7)
        self.assertEqual(sum(faces.values()),3)
        self.assertEqual(sum(red.red_filled(gold,t) for t in refreshed.tiles.values()),3)

    def test_gold_face_detection_not_confused_by_bright_yellow_reward(self):
        colors=np.array([[(247,168,51),(255,196,0),(240,200,90),(99,86,93)]],dtype=np.uint8)
        self.assertEqual(red._red(colors).tolist(),[[True,False,False,False]])

    def test_dark_geometry_without_numbered_heading_does_not_start_play(self):
        im=dark_sample(header=False)
        with patch.object(red,"red_numbered_level",return_value=None):
            self.assertIsNone(red.red_layout(im,timed=False))

    def test_dark_blank_numbered_catalog_queue_remains_exclusive(self):
        im=dark_sample()
        with patch.object(red,"red_numbered_level",return_value=9876):
            layout=red.red_layout(im,timed=False)
        words=["CAT","ARC","AIR"]
        entries=[{"level":9876,"wheel":"ACIRT","answers":words},
                 {"level":9999,"wheel":"ACIRT","answers":["RAT","TAR"]}]
        lex=Mock()
        lex.candidates.side_effect=AssertionError("bank-only expected")
        wheel=[SimpleNamespace(letter=c) for c in "ACIRT"]
        scan=red.scan_red_candidates(im,layout,wheel,lex,entries,level=9876)
        self.assertEqual(scan.bank_status,"matched")
        self.assertEqual({c.word for c in scan.primary+scan.recovery},set(words))
        lex.candidates.assert_not_called()


class DarkGutterTest(TestCase):
    def test_one_pixel_width_change_preserves_dark_blank(self):
        pixels = np.full((100, 100, 3), 65, dtype=np.uint8)
        for edge in (21, 79):
            pixels[edge, :] = 195
            pixels[:, edge] = 195
        for width in (54, 55):
            self.assertTrue(red._dark_face(pixels, 50, 50, width))
        pixels[:, 79] = 65
        pixels[:, 21] = 65
        self.assertFalse(red._dark_face(pixels, 50, 50, 55))
