"""Optional offline regression using the private Dec 28 Lab recording."""
import os
import unittest
import zipfile

import numpy as np
from PIL import Image

from wordscaper.vision.level_button import detect_level_button


class SeasonalHomeTest(unittest.TestCase):
    @unittest.skipUnless(os.getenv("WORDSCAPER_410_ZIP"), "Set WORDSCAPER_410_ZIP to ios_20261228_213806_116741.zip")
    def test_seasonal_home_and_popup(self):
        with zipfile.ZipFile(os.environ["WORDSCAPER_410_ZIP"]) as session:
            for index in range(1, 11):
                with self.subTest(frame=index), session.open(f"frames/frame_{index:07d}.png") as source:
                    image = np.asarray(Image.open(source).convert("RGB"))[:, :, ::-1].copy()
                    button = detect_level_button(image)
                    if index in (2, 3, 4):
                        self.assertIsNone(button)
                    else:
                        self.assertIsNotNone(button)
                        self.assertEqual(button.level, 410)
                        x, y = button.center
                        self.assertAlmostEqual(x, 360, delta=10)
                        self.assertAlmostEqual(y, 1093, delta=10)
