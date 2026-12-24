"""Unseen colors require a verified word transition, not global color seeds."""
from dataclasses import replace
import math
import itertools
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from test_cyan_numbered_crossword import sample, TOP, BOTTOM
from wordscaper.vision import red_crossword as red
from wordscaper.device import red_play

COLORS=((50,190,80),(120,225,30),(10,165,135),(25,90,210),
        (215,35,175),(235,105,177),(45,190,190),(20,105,230))

class AdaptiveColorTests(TestCase):
    def setUp(self):
        self.before=sample()
        self.layout=red.red_layout(self.before,timed=True)
        self.blanks=list(self.layout.tiles.values())
        self.centers={t.center for c,t in self.layout.tiles.items() if c.row==min(k.row for k in self.layout.tiles)}

    def transition(self,after,word="CAT",layout=None,before=None):
        layout=layout or self.layout
        return red.unfamiliar_word_fills(before or self.before,after,layout,
                         [t for t in layout.tiles.values() if not t.filled],word)

    def test_unseen_hue_matrix(self):
        for color in COLORS:
            with self.subTest(color=color):
                # Use the same before appearance except for the completed row.
                after=sample(TOP,color=color)
                changes=self.transition(after)
                self.assertEqual(set(changes),self.centers)
                self.assertTrue(red.stable_unfamiliar_fills(changes,self.transition(after.copy())))
                self.assertFalse(red.stable_unfamiliar_fills(changes,{}))
                self.assertTrue(all(red.similar_fill_rgb(v,color) for v in changes.values()))
                # Unfamiliar palettes do not become global square seeds.
                self.assertFalse(red.red_boxes(after))
    def test_dark_glyph_on_lime(self):
        color=COLORS[1]
        after=sample(TOP,color=color)
        d=ImageDraw.Draw(after)
        font=ImageFont.truetype("DejaVuSans.ttf",33)
        for i,ch in enumerate("CAT"):
            x,y=230+69*i,340
            d.rounded_rectangle((x,y,x+63,y+63),radius=5,fill=color)
            d.text((x+32,y+32),ch,font=font,fill=(25,25,25),anchor="mm")
        self.assertEqual(set(self.transition(after)),self.centers)
        tile=next(t for t in self.blanks if t.center in self.centers)
        x,y=tile.center;r=round(tile.width*.36)
        ink=red._tile_ink(np.asarray(after)[y-r:y+r,x-r:x+r],replace(tile,filled=True,fill_rgb=color))
        self.assertTrue(.025<ink.mean()<.55)

    def test_no_confirmation_for_scenery_reward_and_plain_color(self):
        color=COLORS[4]
        self.assertFalse(self.transition(Image.new("RGB",self.before.size,color)))
        stripe=self.before.copy()
        ImageDraw.Draw(stripe).rectangle((0,340,719,403),fill=color)
        self.assertFalse(self.transition(stripe))
        art=self.before.copy()
        d=ImageDraw.Draw(art)
        for t in self.blanks:
            x,y=t.center
            d.ellipse((x-21,y-21,x+21,y+21),fill=color)
        self.assertFalse(self.transition(art))
        plain=self.before.copy()
        d=ImageDraw.Draw(plain)
        for t in self.blanks:
            if t.center in self.centers:
                d.rounded_rectangle((t.x,t.y,t.x+t.width,t.y+t.height),radius=5,fill=color)
        self.assertFalse(self.transition(plain))
        self.assertFalse(self.transition(sample(TOP,color=color),word="CART"))
        self.assertFalse(self.transition(sample({(0,0)},color=color)))
        # Already-filled observations are not a new transition.
        after=sample(TOP,color=color)
        self.assertFalse(self.transition(after,before=after))
        popup=after.copy()
        d=ImageDraw.Draw(popup)
        for t in self.blanks:
            if t.center not in self.centers:
                d.rectangle((t.x,t.y,t.x+t.width,t.y+t.height),fill=(220,220,220))
        self.assertFalse(self.transition(popup))
        self.assertFalse(red.stable_unfamiliar_fills(self.transition(after),self.transition(sample(BOTTOM,color=color))))

    def test_new_color_remains_verified_and_supports_single_crossing(self):
        color=COLORS[0]
        first=sample(TOP|BOTTOM,color=color)
        known=replace(self.layout,tiles={c:replace(t,filled=True,fill_rgb=color)
                         if t.center in self.centers or c.row==max(k.row for k in self.layout.tiles)
                         else t for c,t in self.layout.tiles.items()})
        retained,faces=red.refresh_red_layout(first,known)
        self.assertIsNotNone(retained)
        self.assertEqual(sum(faces.values()),6)
        after=sample(TOP|BOTTOM|{(1,1)},color=color)
        changes=self.transition(after,layout=retained,before=first)
        self.assertEqual(len(changes),1)

    def test_live_verifier_learns_only_after_catalog_preview_and_two_frames(self):
        after=sample(TOP,color=COLORS[4])
        wheel=[SimpleNamespace(letter=ch,center=(360+150*math.cos(i*math.tau/4),
                   1150+150*math.sin(i*math.tau/4))) for i,ch in enumerate("ACRT")]
        targets=tuple(t for t in self.blanks if t.center in self.centers)
        scan=red.RedScan("ACRT",("___",),[red.RedCandidate("CAT",targets,"___",preferred=True)],
                         [],801,"matched",("CAT","ART","TAR"))
        native=Mock()
        native.capture.return_value=self.before
        native.capture_fresh.side_effect=[after,after.copy()]
        native.swipe_points.return_value="match"
        state=red_play.RedPlayState(level=801,require_level=True,level_checked=True)
        with patch.object(red_play,"detect_wheel_letters",return_value=wheel), \
             patch.object(red_play,"scan_red_candidates",return_value=scan):
            progress,_=red_play.play_red_crossword(native,self.before,self.layout,state,
                guard=lambda:None,tesseract_cmd=None,to_bgr=np.asarray,
                same_surface=lambda *args:True,build_path=lambda w,wh:w,
                lexicon=Mock(),entries=[],batch_limit=1)
        self.assertTrue(progress)
        self.assertEqual(state.confirmed,{"CAT"})
        self.assertEqual(native.capture_fresh.call_count,2)
        self.assertEqual(sum(t.fill_rgb is not None for t in state.layout.tiles.values()),3)
        self.assertIsNotNone(red.refresh_red_layout(after,state.layout)[0])

    def test_unfamiliar_hue_fails_closed_without_exact_swipe_context(self):
        for preview,status,surface in (("unknown","matched",True),
                                      ("mismatch","matched",True),
                                      ("match","unidentified",True),
                                      ("match","matched",False)):
            with self.subTest(preview=preview,status=status,surface=surface):
                before=sample()
                layout=red.red_layout(before,timed=True)
                after=sample(TOP,color=COLORS[4])
                wheel=[SimpleNamespace(letter=ch,center=(360+150*math.cos(i*math.tau/4),
                           1150+150*math.sin(i*math.tau/4))) for i,ch in enumerate("ACRT")]
                targets=tuple(t for t in layout.tiles.values() if t.center in self.centers)
                scan=red.RedScan("ACRT",("___",),[red.RedCandidate("CAT",targets,"___",preferred=True)],
                                 [],801,status,("CAT","ART","TAR"))
                native=Mock()
                native.capture.return_value=before
                native.capture_fresh.return_value=after
                native.swipe_points.return_value=preview
                state=red_play.RedPlayState(level=801,require_level=True,level_checked=True)
                # Preserve real preflight, but simulate a changed wheel at release.
                same=lambda a,b,*args: surface or np.array_equal(a,b)
                with patch.object(red_play,"detect_wheel_letters",return_value=wheel), \
                     patch.object(red_play,"scan_red_candidates",return_value=scan), \
                     patch.object(red_play.time,"monotonic",side_effect=itertools.count(step=.15)):
                    progress,_=red_play.play_red_crossword(native,before,layout,state,
                        guard=lambda:None,tesseract_cmd=None,to_bgr=np.asarray,
                        same_surface=same,build_path=lambda w,wh:w,
                        lexicon=Mock(),entries=[],batch_limit=1)
                self.assertFalse(progress)
                self.assertFalse(state.confirmed)
                self.assertFalse(any(t.fill_rgb is not None for t in state.layout.tiles.values()))
