"""Offline tests for independently verified translucent-grid recovery."""
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wordscaper.vision import red_crossword as red
from wordscaper.device import red_play, bank_first
from wordscaper.vision.wheel import WheelLetter

class BlankNumberedCatalogTests(unittest.TestCase):
    def setUp(self):
        # Abstract original test board. An independently fitted lattice
        # bridges one tile whose standalone vertical edges were lost.
        self.frame=Image.new("RGB",(720,1561),(148,166,179))
        draw=ImageDraw.Draw(self.frame)
        self.cells={(0,0),(0,1),(0,2),(1,1),(2,0),(2,1),(2,2)}
        for r,c in self.cells:
            x,y=235+c*78,300+r*78
            draw.rectangle((x,y,x+70,y+70),fill=(232,233,235))
        self.seeds=[(235+c*78,300+r*78,71,71)
                    for r,c in self.cells if (r,c)!=(1,1)]
        self.entry={"level":801,"wheel":"ACRT","answers":["CAT","ART","TAR"]}
        self.wheel=[]
        for i,ch in enumerate("ACRT"):
            theta=2*np.pi*i/4
            x,y=round(360+160*np.sin(theta)),round(1160+160*np.cos(theta))
            self.wheel.append(WheelLetter(ch,x-20,y-30,40,60,99))
        self.shape=(1561,720,3)

    def test_expanded_candidate_requires_exact_catalog_shape(self):
        with patch.object(red,"_light_edge_boxes",return_value=self.seeds):
            candidate=red.catalog_light_layout(self.frame,[])
            self.assertIsNotNone(candidate)
            self.assertEqual(candidate.occupied_count,len(self.cells))
            self.assertEqual(sorted(s.length for s in candidate.slots),[3,3,3])
            self.assertEqual(red.infer_light_catalog_level([self.entry],"ACRT",candidate),801)
            wrong=dict(self.entry,answers=["CART","ART","TAR"])
            self.assertIsNone(red.infer_light_catalog_level([wrong],"ACRT",candidate))
            self.assertIsNone(red.infer_light_catalog_level([self.entry],"ACDT",candidate))
            self.assertIsNone(red.infer_light_catalog_level([self.entry], "ACRT", candidate,802))
            ambiguous=[self.entry,dict(self.entry,level=802)]
            self.assertIsNone(red.infer_light_catalog_level(ambiguous,"ACRT",candidate))
            self.assertEqual(red.infer_light_catalog_level(ambiguous,"ACRT",candidate,801),801)
            self.assertIsNone(red.red_layout(self.frame,[],timed=False))

    def test_bootstrap_requires_whole_live_ring(self):
        with patch.object(red,"_light_edge_boxes",return_value=self.seeds):
            match=red_play.catalog_light_bootstrap(self.frame,[self.entry],lambda:self.wheel,self.shape,boxes=[])
            self.assertIsNotNone(match)
            self.assertEqual(match[0].occupied_count,7)
            self.assertEqual(match[1],801)
            self.assertIsNone(red_play.catalog_light_bootstrap(self.frame,[self.entry],
                lambda:self.wheel[:2],self.shape,boxes=[]))
        read=Mock(side_effect=AssertionError("No OCR on featureless screen"))
        self.assertIsNone(red_play.catalog_light_bootstrap(Image.new("RGB",self.frame.size,(220,220,200)),
                          [self.entry],read,self.shape,boxes=[]))
        read.assert_not_called()

    def test_bank_first_uses_light_geometry_when_header_and_normal_grid_fail(self):
        bgr=np.asarray(self.frame)[:,:,::-1]
        for hint in (None,801):
            state=bank_first.BankFirstState()
            native=Mock()
            with patch.object(red,"_light_edge_boxes",return_value=self.seeds), \
                 patch.object(bank_first,"detect_level",return_value=None), \
                 patch.object(bank_first,"detect_wheel_letters",return_value=self.wheel), \
                 patch.object(bank_first,"detect_grid",side_effect=ValueError("no normal grid")):
                with self.assertRaisesRegex(RuntimeError,"stop before swipe"):
                    bank_first.play_bank_first(native,self.frame,[self.entry],state,
                        guard=Mock(side_effect=RuntimeError("stop before swipe")),
                        tesseract_cmd=None,to_bgr=lambda _:bgr,same_surface=lambda *a:True,
                        build_path=None,completion_level=None,opened_level=hint)
            self.assertEqual(state.level,801)
            self.assertEqual(len(state.anchors),7)
            self.assertIsNone(state.fallback_reason)
            native.swipe_points.assert_not_called()

    def test_expired_badge_remains_visible_even_without_ocr(self):
        im=Image.new("RGB",(720,1561),(180,169,150))
        d=ImageDraw.Draw(im)
        d.ellipse((298,126,362,191),fill=(62,59,61),outline=(164,38,32),width=7)
        d.text((330,171),"0:00",font=ImageFont.truetype("DejaVuSans.ttf",22),fill="white",anchor="mm")
        self.assertTrue(red.star_rush_badge_hint(im))
        with patch.object(red,"resolve_tesseract_cmd",return_value="ocr"),patch.object(red,"_ocr",return_value="0:00"):
            self.assertTrue(red.red_timer(im))
        with patch.object(red,"resolve_tesseract_cmd",return_value="ocr"),patch.object(red,"_ocr",return_value=""):
            self.assertFalse(red.red_timer(im))
            self.assertTrue(red.star_rush_badge_hint(im))
        self.assertFalse(red.star_rush_badge_hint(Image.new("RGB",im.size,(180,169,150))))

if __name__=="__main__":
    unittest.main()
