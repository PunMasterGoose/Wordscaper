"""Generic regression fixtures for bright filled squares and hidden headings."""
import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wordscaper.vision import red_crossword as red
from wordscaper.vision import wheel


def medium_glyph(letter, bright):
    background=(159,146,127)
    foreground=(255,255,255) if bright else (10,10,10)
    frame=Image.new("RGB",(160,160),background)
    d=ImageDraw.Draw(frame)
    d.rectangle((40,30,56,117),fill=foreground)
    d.rectangle((40,30,88,78),fill=foreground)
    d.rectangle((55,43,74,68),fill=background)
    if letter=="D":
        d.rectangle((74,65,88,112),fill=foreground)
        d.rectangle((40,101,88,117),fill=foreground)
    if letter=="R":
        d.line((63,76,87,116),fill=foreground,width=14)
    return np.asarray(frame),(40,30,49,88)


def yellow_sample():
    w,h=720,1561
    # An original abstract lattice on a textured, bright two-tone background.
    gradient=np.linspace((205,214,231),(240,220,183),h).astype(np.uint8)
    image=Image.fromarray(np.repeat(gradient[:,None,:],w,axis=1))
    d=ImageDraw.Draw(image)
    d.rectangle((0,570,w,589),fill=(220,195,150))
    d.rectangle((0,590,w,608),fill=(248,244,228))
    cells={(0,0),(0,1),(0,2),(1,1),(2,0),(2,1),(2,2)}
    for row,col in cells:
        x,y=240+60*col,360+60*row
        color=(248,250,48) if row==0 else (105,100,96)
        d.rounded_rectangle((x,y,x+54,y+54),radius=3,fill=color)
        if row==0:
            # Distinct dark marks inside completed yellow faces.
            d.rectangle((x+23,y+14,x+27,y+39),fill=(20,25,100))
        elif (row,col) in {(1,1),(2,0),(2,1)}:
            d.ellipse((x+12,y+12,x+42,y+42),fill=(250,181,35))
            d.ellipse((x+17,y+16,x+37,y+36),fill=(245,236,45))
    return image, len(cells)


class StarRushCrosswordTests(unittest.TestCase):
    def test_medium_wheel_p_uses_both_ink_polarities(self):
        for bright in (False,True):
            image,box=medium_glyph("P",bright)
            self.assertEqual(wheel._correct_glyph_shape(image,box,("D",96)),("P",97.0))
            for letter in ("D","R"):
                image,box=medium_glyph(letter,bright)
                self.assertEqual(wheel._correct_glyph_shape(image,box,(letter,96)),(letter,96))

    def test_lemon_faces_and_coin_decorations(self):
        image,count=yellow_sample()
        layout=red.red_layout(image,timed=False)
        self.assertIsNotNone(layout)
        self.assertEqual(len(layout.tiles),count)
        self.assertEqual(sum(t.filled for t in layout.tiles.values()),3)
        self.assertEqual(sum(red.red_tile_faces(image,layout).values()),3)
        self.assertEqual(sum(red.red_filled(image,t) for t in layout.tiles.values()),3)

    def test_hidden_header_recovers_only_exact_unique_bank_shape(self):
        image,_=yellow_sample()
        layout=red.red_layout(image,timed=False)
        # Original example catalog rows, one exact and one with an extra word.
        lengths=sorted(s.length for s in layout.slots)
        self.assertEqual(lengths,[3,3,3])
        entry={"level":901,"wheel":"ACRT","answers":["CAT","ART","TAR"]}
        wrong={"level":902,"wheel":"ACRT","answers":["CAT","ART","TAR","RAT"]}
        self.assertEqual(red.infer_numbered_level([entry,wrong],"ACRT",layout),901)
        self.assertIsNone(red.infer_numbered_level([entry,dict(entry,level=903)],"ACRT",layout))
        self.assertIsNone(red.infer_numbered_level([wrong],"ACRT",layout))
        self.assertIsNone(red.infer_numbered_level([entry],"ACDT",layout))

    def test_star_rush_time_in_lower_header_is_read_only_with_blue_badge(self):
        image=Image.new("RGB",(720,1561),(200,180,150))
        d=ImageDraw.Draw(image)
        d.ellipse((298,126,362,191),fill=(25,58,135))
        d.text((330,171),"0:00",font=ImageFont.truetype("DejaVuSans.ttf",22),
               fill="white",anchor="mm")
        cmd=red.resolve_tesseract_cmd(required=False)
        if cmd is None:
            self.skipTest("Tesseract unavailable")
        self.assertTrue(red.red_timer(image,cmd))
        d.rectangle((298,155,362,190),fill=(25,58,135))
        self.assertFalse(red.red_timer(image,cmd))


if __name__=="__main__":
    unittest.main()


class HiddenStarRushCatalogTests(unittest.TestCase):
    def test_hidden_yellow_heading_does_not_start_dictionary(self):
        from unittest.mock import Mock,patch
        from wordscaper.device import red_play
        from types import SimpleNamespace
        image,_=yellow_sample()
        layout=red.red_layout(image,timed=False)
        lex=Mock()
        lex.candidates.side_effect=AssertionError("dictionary should not be used")
        wheel=[SimpleNamespace(letter=c) for c in "ACRT"]
        entries=[{"level":901,"wheel":"ACRT","answers":["CAT","ART","TAR"]},
                 {"level":902,"wheel":"ACRT","answers":["CAT","ART","TAR","RAT"]}]
        state=red_play.RedPlayState()
        with patch.object(red_play,"red_numbered_level",return_value=None):
            red_play._read_board_level(state,image,layout,None,None,entries,"ACRT")
        self.assertTrue(state.require_level)
        scan=red_play._bank_scan(state,image,layout,wheel,lex,entries,None)
        self.assertEqual(scan.bank_status,"matched")
        self.assertEqual(scan.level,901)
        lex.candidates.assert_not_called()

    def test_near_shape_requires_multiple_independent_completed_words(self):
        from types import SimpleNamespace
        from wordscaper.models import GridLayout
        # A phantom slot changes the exact shape: only two independently
        # read completed words may rescue the unique nearby catalog row.
        _,layout=(None,GridLayout(0,0,{},[SimpleNamespace(length=n) for n in (3,4,4,5)]))
        entries=[{"level":319,"wheel":"AEHLLT","answers":["HALL","HEAT","TELL","LATHE"]},
                 {"level":1847,"wheel":"AEHLLT","answers":["HEAL","TALL","HELL","LATHE","LETHAL"]}]
        self.assertIsNone(red.infer_numbered_level(entries,"AEHLLT",layout))
        self.assertIsNone(red.infer_numbered_level(entries,"AEHLLT",layout,{"HALL"}))
        self.assertEqual(red.infer_numbered_level(entries,"AEHLLT",layout,{"HALL","HEAT"}),319)
        self.assertIsNone(red.infer_numbered_level(entries+[dict(entries[0],level=444)],
                          "AEHLLT",layout,{"HALL","HEAT"}))

    def test_pause_resume_identity_requires_same_live_board_and_wheel(self):
        from unittest.mock import Mock
        from wordscaper.device import red_play
        from types import SimpleNamespace
        image,_=yellow_sample()
        layout=red.red_layout(image,timed=False)
        state=red_play.RedPlayState(level=319,reference=np.asarray(image),
             wheel=[SimpleNamespace(letter=c) for c in "AEHLLT"],layout=layout,
             scan=red.RedScan("AEHLLT",(),[],[],319,"matched"))
        snapshot=red_play.catalog_resume_snapshot(state)
        state.reset()
        self.assertEqual(red_play.catalog_resume_hint(snapshot,image,np.asarray(image),lambda *a:True),319)
        self.assertIsNone(red_play.catalog_resume_hint(snapshot,image,np.asarray(image),lambda *a:False))
        blank=Image.new("RGB",image.size,"black")
        self.assertIsNone(red_play.catalog_resume_hint(snapshot,blank,np.asarray(blank),lambda *a:True))
