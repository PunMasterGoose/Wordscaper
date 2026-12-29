"""Optional, device-free regressions. ZIPs stay on the operator's machine."""
import io
import json
import os
from pathlib import Path
import zipfile

import pytest
from PIL import Image

from wordscaper.device import numbered_queue as queue
from wordscaper.device.runner import pil_to_bgr, _same_play_surface
from wordscaper.solver.answer_bank import load_answer_bank
from wordscaper.vision.level_button import detect_level_button


def frames(name, indices):
    folder = os.environ.get("WORDSCAPER_REPLAYS")
    if not folder:
        pytest.skip("Set WORDSCAPER_REPLAYS to the local Dec 29 ZIP directory")
    with zipfile.ZipFile(Path(folder)/f"ios_20261229_{name}.zip") as z:
        data = json.loads(z.read("session.json"))["frames"]
        for index in indices:
            entry = data[index]
            frame = Image.open(io.BytesIO(z.read(entry["path"]))).convert("RGB")
            frame.info.update(entry)
            yield frame


@pytest.mark.parametrize("session,level",[("072903_754530",511),("075932_900699",531)])
def test_home(session,level):
    for frame in frames(session,[-3,-2,-1]):
        button = detect_level_button(pil_to_bgr(frame))
        assert button and button.level == level


def test_538_partial_and_delayed():
    stale, stable, last = frames("084227_245802",[17,21,-1])
    image = pil_to_bgr(last)
    wheel = queue.detect_wheel_letters(image,require_ring=True)
    bank = load_answer_bank("data/wordscapes_answers.json")
    entry = queue.exact_catalog_entry(bank,538,wheel)
    assert entry and queue.complete_wheel(wheel,image)
    assert queue.red_numbered_level(last)==538
    assert queue.resume_priority(last,wheel,set(entry["answers"]),None,entry)=={"OGRE","RIFE"}
    for frame in (stale,stable,last):
        assert detect_level_button(pil_to_bgr(frame)) is None
        assert bool(_same_play_surface(image,pil_to_bgr(frame),wheel,None)) == (frame is not stale)
    from wordscaper.vision.observation import FrameObservation
    from wordscaper.device.reliability import BoardRecord
    q = queue.NumberedQueue(level=538,reference=image,heading=last,wheel=wheel,
                            record=BoardRecord(frozenset(entry["answers"])),
                            delayed_after=stale.info["native_frame_id"]-1)
    def verify(frame):
        return q.recheck_delayed(FrameObservation(frame,pil_to_bgr),bank,538,None,_same_play_surface)
    assert not verify(stale)
    assert verify(stable)
