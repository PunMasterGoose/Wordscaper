"""Original abstract fixtures for light tiles on high-brightness scenery."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

from wordscaper.vision import red_crossword as red
from wordscaper.device import red_play


def translucent_sample():
    # Changing bright scenery defeats global pale segmentation. The
    # game-independent test lattice is a cross of short intersecting slots.
    w,h=720,1561
    gradient=np.array([(130,154,180),(205,212,218),(231,206,130),
                       (215,174,102),(95,128,136)],dtype=float)
    y=np.arange(h)
    colors=np.column_stack([np.interp(y,[0,300,470,625,900],gradient[:,i])
                            for i in range(3)])
    bg=np.repeat(colors[:,None,:],w,axis=1).astype(np.uint8)
    cells={(0,0),(0,1),(0,2),(1,1),(2,0),(2,1),(2,2)}
    for r,c in cells:
        x,yy=235+c*78,300+r*78
        bg[yy:yy+71,x:x+71] = (.77*255+.23*bg[yy:yy+71,x:x+71]).astype(np.uint8)
    im=Image.fromarray(bg)
    d=ImageDraw.Draw(im)
    d.ellipse((x+16,yy+16,x+48,yy+42),fill=(42,73,102))
    return im,cells


class LightTimerBoardTests(unittest.TestCase):
    def test_empty_timer_board_uses_edges_not_global_color_mask(self):
        im,cells=translucent_sample()
        self.assertEqual(red.red_boxes(im),[])
        self.assertLess(len(red._pale_boxes(im)),len(cells))
        layout=red.red_layout(im,timed=True)
        self.assertIsNotNone(layout)
        self.assertEqual(len(layout.tiles),len(cells))
        self.assertEqual(sorted(s.length for s in layout.slots),[3,3,3])
        self.assertFalse(any(t.filled for t in layout.tiles.values()))
        faces=red.red_tile_faces(im,layout)
        self.assertEqual(len(faces),len(cells))
        self.assertFalse(any(faces.values()))

    def test_timer_only_scenery_is_not_a_crossword(self):
        im,_=translucent_sample()
        # Remove all rectangles, retaining a bright featureless background.
        im=Image.new("RGB",im.size,(220,220,200))
        self.assertIsNone(red.red_layout(im,timed=True))

    def test_catalog_match_on_empty_board_avoids_dictionary(self):
        im,_=translucent_sample()
        layout=red.red_layout(im,timed=True)
        entries=[{"level":801,"wheel":"ACRT","answers":["CAT","ART","TAR"]},
                 {"level":802,"wheel":"ACRT","answers":["CAT","ART","TAR","RAT"]}]
        wheel=[SimpleNamespace(letter=c) for c in "ACRT"]
        lex=Mock()
        lex.candidates.side_effect=AssertionError("must not guess dictionary words")
        state=red_play.RedPlayState()
        with patch.object(red_play,"red_numbered_level",return_value=None), \
             patch.object(red_play,"numbered_palette",return_value=True):
            red_play._read_board_level(state,im,layout,None,None,entries,"ACRT")
        scan=red_play._bank_scan(state,im,layout,wheel,lex,entries,None)
        self.assertEqual(scan.level,801)
        self.assertEqual(scan.bank_status,"matched")
        self.assertEqual(set(scan.bank_answers),{"CAT","ART","TAR"})
        lex.candidates.assert_not_called()
        # A newly measured phantom slot must not enlarge a catalog-matched
        # layout when the original physical faces still agree.
        state.layout=layout
        state.scan=scan
        state.reference=np.asarray(im)
        state.wheel=wheel
        phantom=Mock()
        with patch.object(red_play,"refresh_red_layout",return_value=(layout,{ })) as refresh:
            self.assertIs(state.stabilize(im,phantom,np.asarray(im),lambda *a:True),layout)
        refresh.assert_called_once_with(im,layout,None)


if __name__=="__main__":
    unittest.main()
