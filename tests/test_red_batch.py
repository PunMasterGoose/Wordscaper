"""Colored crossword batching: verify each word, never batch across screens."""
import math
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from wordscaper.models import Cell, GridLayout, Tile, build_slots
from wordscaper.solver.lexicon import Lexicon
from wordscaper.vision import red_crossword as red


def two_rows():
    tiles={}
    for row in (0,2):
        for col in range(3):
            cell=Cell(row,col)
            tiles[cell]=Tile(cell,150+80*col,280+80*row,72,72)
    layout=GridLayout(3,3,tiles,build_slots(tiles))
    def make(rows):
        frame=Image.new('RGB',(720,1561),(25,54,85))
        draw=ImageDraw.Draw(frame)
        for cell,tile in tiles.items():
            color=(242,121,37) if cell.row in rows else (216,222,229)
            draw.rounded_rectangle((tile.x,tile.y,tile.x+tile.width-1,tile.y+tile.height-1),
                                   radius=6,fill=color)
        return frame
    choices=[red.RedCandidate(word,tuple(t for c,t in tiles.items() if c.row==row),'___',preferred=True)
             for row,word in ((0,'CAT'),(2,'ACT'))]
    scan=red.RedScan('ACT',('___','___'),choices,[])
    wheel=[SimpleNamespace(letter=letter,center=(360+150*math.cos(i*math.tau/3),
                                               1150+150*math.sin(i*math.tau/3)))
           for i,letter in enumerate('ACT')]
    return layout,make(set()),make({0}),make({0,2}),scan,wheel


class RedBatchTests(TestCase):
    def _play(self, *, changed_surface=False, limit=8):
        from wordscaper.device import red_play
        layout,initial,one,both,scan,wheel=two_rows()
        native=Mock(); native.swipe_points.return_value='match'
        native.capture.side_effect=[initial,one]
        native.capture_fresh.side_effect=[one,one.copy(),both,both.copy()]
        state=red_play.RedPlayState()
        same=lambda a,b,*_: not (changed_surface and np.array_equal(b,np.asarray(one)))
        with patch.object(red_play,'detect_wheel_letters',return_value=wheel) as detect, \
             patch.object(red_play,'scan_red_candidates',return_value=scan):
            progressed,latest=red_play.play_red_crossword(native,initial,layout,state,
                guard=lambda:None,tesseract_cmd=None,to_bgr=np.asarray,same_surface=same,
                build_path=lambda word,w:word,lexicon=Lexicon(['CAT','ACT']),entries=[],batch_limit=limit)
        return native,state,progressed,latest,detect

    def test_two_words_in_one_route_but_each_gets_fresh_preflight_and_verification(self):
        native,state,progressed,latest,detect=self._play()
        self.assertTrue(progressed)
        self.assertEqual(state.confirmed,{'CAT','ACT'})
        self.assertEqual([x.kwargs['target'] for x in native.swipe_points.call_args_list],['CAT','ACT'])
        self.assertEqual(native.capture.call_count,2)
        self.assertEqual(native.capture_fresh.call_count,4)
        self.assertTrue(all(t.filled for t in state.layout.tiles.values()))
        detect.assert_called_once()

    def test_changed_surface_returns_to_router_without_second_swipe(self):
        native,state,progressed,latest,detect=self._play(changed_surface=True)
        self.assertTrue(progressed)
        self.assertEqual(state.confirmed,{'CAT'})
        native.swipe_points.assert_called_once()
        self.assertEqual(native.capture_fresh.call_count,2)

    def test_single_word_mode_remains_single_word(self):
        native,state,progressed,latest,detect=self._play(limit=1)
        self.assertTrue(progressed)
        self.assertEqual(state.confirmed,{'CAT'})
        native.swipe_points.assert_called_once()


class RedGlyphCacheTests(TestCase):
    def test_positive_same_tile_glyph_reused_but_changed_glyph_reread(self):
        tile=Tile(Cell(0,0),80,80,72,72,filled=True)
        def draw(letter):
            im=Image.new('RGB',(240,240),(242,121,37))
            try:
                font=ImageFont.load_default(size=42)
            except TypeError:
                font=ImageFont.truetype('DejaVuSans.ttf',42)
            ImageDraw.Draw(im).text(tile.center,letter,font=font,fill='white',anchor='mm')
            return im
        a,b=draw('A'),draw('B');cache={}
        with patch.object(red,'_template_letter',return_value=None), \
             patch.object(red,'read_letter',side_effect=['A','B']) as read:
            self.assertEqual(red._cached_tile_letter(a,tile,[], 'tesseract',cache),'A')
            self.assertEqual(red._cached_tile_letter(a.copy(),tile,[], 'tesseract',cache),'A')
            self.assertEqual(red._cached_tile_letter(b,tile,[], 'tesseract',cache),'B')
            self.assertEqual(read.call_count,2)

    def test_cache_cleared_with_board_identity(self):
        from wordscaper.device.red_play import RedPlayState
        state=RedPlayState();state.letter_cache[('previous',)]=object()
        state.reset()
        self.assertFalse(state.letter_cache)
