"""Native frame geometry and Lab diagnostics without an attached device."""
import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest

from phonebotcore.lab.session import SessionRecorder
from wordscaper.device.native_transport import VideoReader, convert_frame


def frame_for(pixels):
    return SimpleNamespace(to_ndarray=lambda format: pixels,
                           to_image=lambda: Image.fromarray(pixels))


def test_padding_crop_rgb_order_and_resized_coordinates():
    pixels = np.full((816, 416, 3), 128, dtype=np.uint8)
    pixels[:800,:400] = (20, 50, 200)
    pixels[350:450,150:250] = (231, 20, 90)
    for fast in (True, False):
        image = convert_frame(frame_for(pixels), dict(width=400,height=800), 200, fast=fast)
        assert image.size == (200,400)
        assert image.getpixel((199,399)) == (20,50,200)
        assert image.getpixel((100,200)) == (231,20,90)
        assert image.info["native_source_size"] == [416,816]
        assert image.info["native_converter"] == ("opencv" if fast else "pillow")


def test_motion_shrink_rechecks_original_geometry():
    pixels = np.full((800,400,3),128,dtype=np.uint8)
    pixels[:600,:300] = (10,45,180)
    frame = frame_for(pixels)
    display = dict(width=400,height=800)
    fast = convert_frame(frame,display,200)
    assert fast.info["native_converter"] == "motion"
    assert fast.tobytes() == convert_frame(frame,display,200,fast=False).tobytes()


@pytest.mark.parametrize("fast", [True,False])
def test_rotation_and_ambiguous_crops_are_rejected(fast):
    pixels = np.full((800,400,3),128,dtype=np.uint8)
    pixels[:420,:300] = (210,40,75)
    for rotation in (90,0):
        with pytest.raises(ValueError):
            convert_frame(frame_for(pixels),dict(width=400,height=800,rotation=rotation),200,fast=fast)


def test_legacy_build_without_array_support():
    original = Image.new("RGB",(200,400),"blue")
    result = convert_frame(SimpleNamespace(to_image=lambda:original),dict(width=200,height=400),200)
    assert result.info["native_converter"] == "pillow"
    assert result.tobytes() == original.tobytes()


def test_lab_saves_pipeline_timings(tmp_path):
    reader = VideoReader(1,200,latest_only=True)
    pixels = np.zeros((400,200,3),dtype=np.uint8)
    reader.converter.start()
    try:
        reader.mailbox.put(frame_for(pixels),dict(width=200,height=400,decode_seconds=.012))
        image = reader.capture(timeout=3)
    finally:
        reader.close()
    recorder = SessionRecorder(tmp_path)
    try:
        recorder.frame(image,reason="sample")
    finally:
        recorder.close()
    with ZipFile(recorder.archive_path) as archive:
        item = json.loads(archive.read("session.json"))["frames"][0]
    assert item["native_decode_seconds"] == .012
    assert item["native_queue_seconds"] >= 0
    assert item["native_rgb_seconds"] >= 0
    assert item["native_resize_seconds"] >= 0
    assert item["native_converter"] == "opencv"
    assert item["native_source_size"] == [200,400]
