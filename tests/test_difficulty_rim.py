"""Home button detection against scenery matching the HARD rim."""
import numpy as np
from PIL import ImageDraw
from unittest.mock import patch

from test_home_navigation import difficulty_capsule
from wordscaper.vision import level_button as home


def test_detached_matching_scenery_does_not_widen_label():
    color = (238,34,42)
    frame = difficulty_capsule("LEVEL 531", rim=color)
    draw = ImageDraw.Draw(frame)
    # Scattered petals on one side, a taller narrow stem on the other.
    draw.rectangle((92,1086,107,1092), fill=color)
    draw.rectangle((628,1072,631,1108), fill=color)
    image = np.asarray(frame)[:,:,::-1].copy()
    box, = home._colored_button_outlines(image)
    x,y,width,height = box
    assert abs(x-190) <= 8 and abs(x+width-530) <= 8
    with patch.object(home, "resolve_tesseract_cmd", return_value="tesseract"), \
         patch.object(home, "_ocr", return_value="LEVEL531"):
        button = home.detect_level_button(image)
    assert button.level == 531
    assert abs(button.center[0]-360) <= 5
    assert abs(button.center[1]-1090) <= 8


def test_scattered_color_without_continuous_sides_does_not_form_button():
    mask = np.zeros((16,50), dtype=bool)
    mask[np.arange(16),np.arange(16)*2] = True
    assert home._supported_rim(mask) is None
