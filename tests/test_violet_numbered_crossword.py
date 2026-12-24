"""Original synthetic board with violet tiles and a bright translucent reward face."""
from unittest import TestCase
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from wordscaper.vision import red_crossword as red


class VioletBoardTests(TestCase):
    def sample(self):
        # Original sunset-like stripes; never classify the gold landscape
        # itself as a filled tile on a violet board.
        image=Image.new("RGB",(720,1561),(206,210,218))
        draw=ImageDraw.Draw(image)
        draw.rectangle((0,400,720,515),fill=(249,222,12))
        draw.rectangle((0,516,720,650),fill=(216,166,35))
        cells={(0,0):"C",(0,1):"A",(0,2):"T",(1,1):None,
               (2,0):"A",(2,1):"R",(2,2):"T"}
        font=ImageFont.truetype("DejaVuSans.ttf",36)
        for (r,c),letter in cells.items():
            x,y=180+c*66,370+r*66
            color=(84,48,218) if letter else (250,241,174)
            draw.rounded_rectangle((x,y,x+60,y+60),radius=5,fill=color)
            if letter:
                draw.text((x+30,y+30),letter,font=font,fill="white",anchor="mm")
            else:
                draw.ellipse((x+13,y+14,x+47,y+46),fill=(20,74,103))
        return image

    def test_violet_tiles_and_decorated_pale_blank(self):
        image=self.sample()
        layout=red.red_layout(image,timed=False)
        self.assertIsNotNone(layout)
        self.assertEqual(len(layout.tiles),7)
        self.assertEqual(sum(t.filled for t in layout.tiles.values()),6)
        self.assertTrue(red.numbered_palette(image,layout))
        faces=red.red_tile_faces(image,layout)
        self.assertEqual(len(faces),7)
        self.assertEqual(sum(faces.values()),6)
        blanks=[t for t in layout.tiles.values() if not t.filled]
        self.assertFalse(red.red_filled_centers(image,blanks,violet=True))
        tile=blanks[0]
        done=image.copy();d=ImageDraw.Draw(done)
        d.rounded_rectangle((tile.x,tile.y,tile.x+tile.width,tile.y+tile.height),radius=5,fill=(84,48,218))
        self.assertEqual(red.red_filled_centers(done,blanks,violet=True),{tile.center})

    def test_completed_bank_words_survive_temporarily_unreadable_glyphs(self):
        from wordscaper.device import red_play
        from unittest.mock import Mock,patch
        layout=red.red_layout(self.sample(),timed=False)
        blanks=tuple(t for t in layout.tiles.values() if not t.filled)
        scan=red.RedScan("ACRT",("A_T",),
             [red.RedCandidate("ART",blanks,"A_T")],[],
             321,"matched",("ART","CAT"),("CAT",))
        state=red_play.RedPlayState(level=321,require_level=True)
        with patch.object(red_play,"scan_red_candidates",return_value=scan):
            state.scan=red_play._bank_scan(state,self.sample(),layout,[],Mock(),[],None)
        self.assertEqual(state.observed_completed,{"CAT"})
        # Notification prevents OCR of a previously read colored word.
        scan.completed=()
        scan.recovery=[red.RedCandidate("CAT",blanks,"?",recovery=True)]
        self.assertEqual([c.word for c in red_play._pending(state)],["ART"])
        state.reset()
        self.assertFalse(state.observed_completed)

    def test_deep_purple_with_very_low_green_is_detected_and_verified(self):
        image=self.sample()
        # Darker royal purple with video compression channel variation.
        data=np.asarray(image).copy()
        mask=red._violet(data)
        for green in (3,9,15):
            with self.subTest(green=green):
                pixels=data.copy()
                pixels[mask]=(100,green,215)
                deep=Image.fromarray(pixels)
                layout=red.red_layout(deep,timed=False)
                self.assertIsNotNone(layout)
                self.assertEqual(len(layout.tiles),7)
                self.assertEqual(sum(t.filled for t in layout.tiles.values()),6)
                self.assertTrue(red.violet_surface(deep,layout))
                faces=red.red_tile_faces(deep,layout)
                self.assertEqual(len(faces),7)
                self.assertEqual(sum(faces.values()),6)
                blanks=[t for t in layout.tiles.values() if not t.filled]
                done=deep.copy()
                draw=ImageDraw.Draw(done)
                for t in blanks:
                    draw.rounded_rectangle((t.x,t.y,t.x+t.width,t.y+t.height),
                                           radius=5,fill=(100,green,215))
                self.assertEqual(red.red_filled_centers(done,blanks,violet=True),
                                 {t.center for t in blanks})
