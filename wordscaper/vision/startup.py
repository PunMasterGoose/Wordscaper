"""Positive Wordscapes screen evidence for AutoLaunch readiness (no input)."""
import numpy as np

from wordscaper.vision.level import detect_level
from wordscaper.vision.level_button import detect_level_button, home_landmarks
from wordscaper.vision.special import word_drop_entry, word_drop_count, read_drop_wheel, valid_drop_wheel
from wordscaper.vision.wheel import detect_wheel_letters, valid_wheel_ring
from wordscaper.vision.popups import detect_prize_dash, prize_dash_panel, detect_star_rush_timeout
from wordscaper.vision.red_crossword import red_layout, compact_countdown


def game_screen_ready(frame, tesseract_cmd=None):
    """Require an existing, game-specific control or a numbered playable board."""
    if frame.width >= frame.height:
        return None
    image = np.asarray(frame.convert("RGB"))[:,:,::-1].copy()
    if home_landmarks(image):
        # This label only means that Wordscapes is in the foreground.
        # The runner still verifies every actionable control independently.
        return "Wordscapes home screen"
    if detect_star_rush_timeout(frame,tesseract_cmd) is not None:
        return "Star Rush timeout"
    # These exact labels work for either SPECIAL PUZZLE or BONUS LEVEL.
    if word_drop_entry(frame,tesseract_cmd) is not None:
        return "Word Drop entrance"
    if compact_countdown(frame):
        # Passive wake only. A timer cannot supply a level or authorize input.
        try:
            wheel = detect_wheel_letters(image,tesseract_cmd=tesseract_cmd,require_ring=True)
        except ValueError:
            return None
        if wheel and valid_wheel_ring([letter.center for letter in wheel],image.shape):
            return "Timed crossword " + "".join(sorted(g.letter for g in wheel))
        return None
    button = detect_level_button(image,tesseract_cmd=tesseract_cmd)
    if button is not None:
        return f"Level {button.level} home button"
    panel = prize_dash_panel(frame)
    if panel is not None and detect_prize_dash(frame,tesseract_cmd,panel=panel) is not None:
        return "Prize Dash"
    # Reuse the exact completion recognition already used by the runner.
    from wordscaper.device.runner import completion_level
    finished = completion_level(frame,tesseract_cmd)
    if finished is not None:
        return f"Level {finished} results"
    level = detect_level(image,tesseract_cmd=tesseract_cmd)
    if level is not None:
        wheel = detect_wheel_letters(image,tesseract_cmd=tesseract_cmd,require_ring=True)
        if valid_wheel_ring([letter.center for letter in wheel],image.shape):
            return f"Level {level} puzzle"
    counter = word_drop_count(frame,tesseract_cmd)
    if counter is not None:
        wheel = read_drop_wheel(frame,tesseract_cmd)
        if valid_drop_wheel(wheel,frame):
            return "Word Drop puzzle"
    # A numbered/dark/crimson board still needs a real wheel as evidence.
    # Timer-only scenes and colored tiles by themselves are not sufficient.
    layout = red_layout(frame,tesseract_cmd=tesseract_cmd)
    if layout is not None:
        wheel = detect_wheel_letters(image,tesseract_cmd=tesseract_cmd,require_ring=True)
        if valid_wheel_ring([letter.center for letter in wheel],image.shape):
            return "Colored crossword"
    return None
