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


class CatalogLastResortTests(TestCase):
    def test_final_retry_only_for_constrained_unfinished_exact_bank_word(self):
        from wordscaper.device.red_play import RedPlayState,_pending
        layout,_,_,_,_,_=two_rows()
        blanks=tuple(layout.tiles.values())
        direct=red.RedCandidate("CAT",blanks,"C__",preferred=True)
        unknown=red.RedCandidate("ACT",blanks,"___",preferred=True)
        near=red.RedCandidate("TAC",blanks,"C__",recovery=True)
        scan=red.RedScan("ACT",("C__","___"),[direct,unknown],[near],319,"matched",("CAT","ACT","TAC"))
        state=RedPlayState(scan=scan,attempts={"CAT":2,"ACT":2,"TAC":1})
        self.assertEqual([c.word for c in _pending(state)],["CAT"])
        state.attempts["CAT"]=3
        self.assertEqual(_pending(state),[])
        state.attempts["CAT"]=2
        scan.bank_status="unidentified"
        self.assertEqual(_pending(state),[])

    def test_duplicate_positions_rotate_without_reusing_glyph(self):
        from wordscaper.device.red_play import _alternate_duplicate_path
        wheel=[SimpleNamespace(letter=c,center=(i*10,i*20)) for i,c in enumerate("AHELT L".replace(" ",""))]
        h,a,l1,l2=[wheel[i].center for i in (1,0,3,5)]
        self.assertEqual(_alternate_duplicate_path("HALL",wheel,[h,a,l1,l2]),[h,a,l2,l1])
        self.assertEqual(_alternate_duplicate_path("HAL",wheel,[h,a,l1]),[h,a,l2])

    def test_native_confirm_can_arrive_after_old_1_6_second_cutoff(self):
        from wordscaper.device import red_play
        layout,initial,one,_,scan,wheel=two_rows()
        initial.info["native_frame_id"]=1
        tick=[0.]
        native=Mock()
        native.capture.return_value=initial
        native.swipe_points.return_value="unknown"
        def fresh(*args,**kwargs):
            tick[0]+=.7
            im=(one if tick[0]>=3.5 else initial).copy()
            im.info["native_frame_id"]=int(tick[0]*10)+2
            return im
        native.capture_fresh.side_effect=fresh
        state=red_play.RedPlayState()
        with patch.object(red_play,"detect_wheel_letters",return_value=wheel), \
             patch.object(red_play,"scan_red_candidates",return_value=scan), \
             patch.object(red_play.time,"monotonic",side_effect=lambda:tick[0]):
            ok,_=red_play.play_red_crossword(native,initial,layout,state,guard=lambda:None,
                tesseract_cmd=None,to_bgr=np.asarray,same_surface=lambda *a:True,
                build_path=lambda w,g:w,lexicon=Lexicon(["CAT","ACT"]),entries=[])
        self.assertTrue(ok)
        self.assertGreater(tick[0],1.6)
        self.assertEqual(state.confirmed,{"CAT"})
        native.swipe_points.assert_called_once()

    def test_final_native_contact_is_bounded_and_releases(self):
        from wordscaper.device.native_ios import NativeIOS
        device=NativeIOS(None,None,None,("start","move","end"))
        device.send=Mock()
        frame=Image.new("RGB",(100,200))
        with patch("wordscaper.device.native_ios.time.sleep") as delay:
            device.swipe_points(frame,[(10,20),(30,40),(50,60)],duration=.85,
                                start_hold=.24,waypoint_hold=.10,end_hold=.28)
        calls=device.send.call_args_list
        self.assertEqual(calls[0].args[1],"start")
        self.assertEqual(calls[-1].args[1],"end")
        self.assertEqual(sum(x.args[1]=="end" for x in calls),1)
        self.assertGreaterEqual(sum(x.args==((.3,.2),"move") for x in calls),2)
        self.assertIn(.28,[x.args[0] for x in delay.call_args_list])

    def test_late_exact_preview_extends_settle_without_second_swipe(self):
        from wordscaper.device import red_play
        layout,initial,one,_,scan,wheel=two_rows()
        initial.info["native_frame_id"]=1
        tick=[0.]
        native=Mock()
        native.capture.return_value=initial
        native.swipe_points.return_value="unknown"
        def fresh(*args,**kwargs):
            tick[0]+=.7
            im=(one if tick[0]>=8.0 else initial).copy()
            im.info["native_frame_id"]=int(tick[0]*10)+2
            return im
        native.capture_fresh.side_effect=fresh
        selection=Mock(verdict="unknown")
        def observe(frame):
            if tick[0]>=4.8:
                selection.verdict="match"
        selection.observe.side_effect=observe
        state=red_play.RedPlayState()
        with patch.object(red_play,"detect_wheel_letters",return_value=wheel), \
             patch.object(red_play,"scan_red_candidates",return_value=scan), \
             patch.object(red_play,"PreviewCheck",return_value=selection), \
             patch.object(red_play.time,"monotonic",side_effect=lambda:tick[0]):
            ok,_=red_play.play_red_crossword(native,initial,layout,state,guard=lambda:None,
                tesseract_cmd=None,to_bgr=np.asarray,same_surface=lambda *a:True,
                build_path=lambda w,g:w,lexicon=Lexicon(["CAT","ACT"]),entries=[])
        self.assertTrue(ok)
        self.assertGreater(tick[0],6.5)
        self.assertLessEqual(tick[0],10.0)
        native.swipe_points.assert_called_once()

    def test_unknown_unconfirmed_gesture_slows_next_candidate_then_recovers(self):
        from wordscaper.device import red_play
        layout,initial,one,both,scan,wheel=two_rows()
        native=Mock()
        native.capture.return_value=initial
        native.swipe_points.side_effect=["unknown","match"]
        tick=[0.]
        def fresh(*a,**k):
            tick[0]+=.7
            return initial.copy() if native.swipe_points.call_count==1 else both.copy()
        native.capture_fresh.side_effect=fresh
        state=red_play.RedPlayState()
        kw=dict(guard=lambda:None,tesseract_cmd=None,to_bgr=np.asarray,
                same_surface=lambda *a:True,build_path=lambda w,g:w,
                lexicon=Lexicon(["CAT","ACT"]),entries=[],batch_limit=1)
        with patch.object(red_play,"detect_wheel_letters",return_value=wheel), \
             patch.object(red_play,"scan_red_candidates",return_value=scan), \
             patch.object(red_play.time,"monotonic",side_effect=lambda:tick[0]):
            ok,_=red_play.play_red_crossword(native,initial,layout,state,**kw)
            self.assertFalse(ok)
            self.assertEqual(state.input_recovery,1)
            ok,_=red_play.play_red_crossword(native,initial,layout,state,**kw)
            self.assertTrue(ok)
        second=native.swipe_points.call_args_list[1]
        self.assertFalse(second.kwargs["fast"])
        self.assertGreaterEqual(second.kwargs["waypoint_hold"],.10)
        self.assertEqual(state.input_recovery,0)
