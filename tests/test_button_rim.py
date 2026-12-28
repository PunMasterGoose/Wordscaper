import unittest
import numpy as np

from wordscaper.vision.level_button import _exclude_detached_rim


class ButtonRimTest(unittest.TestCase):
    def test_detached_edge_in_430_crop(self):
        mask = np.zeros((56, 306), dtype=bool)
        mask[12:44, 37:248] = True
        mask[:, 301:] = True
        for side in (mask, mask[:, ::-1]):
            clean = _exclude_detached_rim(side)
            self.assertEqual(clean.sum(), 32 * 211)

    def test_keep_close_digit_and_wide_edge(self):
        for start, edge in ((280, 301), (180, 282)):
            mask = np.zeros((56, 306), dtype=bool)
            mask[12:44, 37:start] = True
            mask[:, edge:] = True
            np.testing.assert_array_equal(_exclude_detached_rim(mask), mask)
