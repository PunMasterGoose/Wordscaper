from PIL import Image, ImageDraw, ImageFont

from wordscaper.vision import results


def _label(frame, point, message, size):
    # Keep this synthetic fixture independent of host-installed fonts.
    try:
        font = ImageFont.load_default(size=size)
        ImageDraw.Draw(frame).text(point,message,font=font,fill="white",anchor="mm")
    except TypeError:  # Pillow 10.0
        small=Image.new("L",(max(1,8*len(message)),12),0)
        ImageDraw.Draw(small).text((0,0),message,fill=255,font=ImageFont.load_default())
        box=small.getbbox()
        small=small.crop(box)
        small=small.resize((round(small.width*size/small.height),size))
        frame.paste((255,255,255),(point[0]-small.width//2,point[1]-small.height//2),small)


def _screen(size=(720,1561), center=(360,1223), heading=True, label="COLLECT"):
    w,h=size
    im=Image.new("RGB",size,(112,67,58))
    if heading:
        _label(im,(w//2,round(h*.22)),"LEVEL 80",round(w*.06))
        _label(im,(w//2,round(h*.26)),"COMPLETE",round(w*.095))
    x,y=center
    bw,bh=round(w*.334),round(h*.047)
    ImageDraw.Draw(im).rounded_rectangle(
        (x-bw//2,y-bh//2,x+bw//2,y+bh//2), radius=bh//2,
        fill=(55,37,28),outline="white",width=max(2,round(w*.005)))
    _label(im,center,label,round(w*.045))
    return im


def test_collect_button_bounds_follow_position_and_resolution():
    for size,center in [
        ((720,1561),(360,965)),
        ((720,1561),(360,1223)),
        ((720,1561),(490,1380)),
        ((540,1171),(180,775)),
    ]:
        im=_screen(size,center)
        boxes=results._capsule_candidates(im)
        assert len(boxes)==1,boxes
        x,y,r,b=boxes[0]
        assert abs((x+r)//2-center[0]) <= 4
        assert abs((y+b)//2-center[1]) <= 4
        assert results._heading_candidates(im,y)


def test_collect_requires_exact_button_and_numbered_heading(monkeypatch):
    monkeypatch.setattr(results,"resolve_tesseract_cmd",lambda *a,**k:"tesseract")
    for label,heading,expected in [
        ("COLLECT","LEVEL80COMPLETE",(80,(360,1224))),
        ("CLAIM","LEVEL80COMPLETE",None),
        ("COLLECT","DAILYREWARD",None),
        ("COLLECT","LEVEL80",None),
    ]:
        def read(mask,cmd,*,psm):
            return label if psm==7 else heading
        monkeypatch.setattr(results,"_ocr",read)
        found=results.collect_completion(_screen())
        if expected is None:
            assert found is None
        else:
            assert found[0]==expected[0]
            assert max(abs(a-b) for a,b in zip(found[1],expected[1]))<=4


def test_collect_without_heading_cannot_be_tapped(monkeypatch):
    monkeypatch.setattr(results,"resolve_tesseract_cmd",lambda *a,**k:"tesseract")
    monkeypatch.setattr(results,"_ocr",lambda mask,cmd,psm:"COLLECT" if psm==7 else "LEVEL80COMPLETE")
    assert results.collect_completion(_screen(heading=False)) is None


def test_unoutlined_text_is_not_a_reward_button(monkeypatch):
    im=Image.new("RGB",(720,1561),(34,45,65))
    _label(im,(360,340),"LEVEL 80",40)
    _label(im,(360,405),"COMPLETE",68)
    _label(im,(360,1223),"COLLECT",34)
    monkeypatch.setattr(results,"resolve_tesseract_cmd",lambda *a,**k:"tesseract")
    monkeypatch.setattr(results,"_ocr",lambda *a,**k: (_ for _ in ()).throw(AssertionError("OCR not needed")))
    assert results.collect_completion(im) is None


def test_skip_completion_taps_detected_reward_once_and_verifies_next_level(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from wordscaper.device import runner

    reward=_screen(center=(490,1380))
    home=Image.new("RGB",reward.size)
    native=Mock()
    native.capture.side_effect=[reward,home]
    monkeypatch.setattr(results,"resolve_tesseract_cmd",lambda *a,**k:"tesseract")
    monkeypatch.setattr(results,"_ocr",lambda mask,cmd,psm:"COLLECT" if psm==7 else "LEVEL80COMPLETE")
    monkeypatch.setattr(runner,"detect_circled_close",lambda *a:None)
    monkeypatch.setattr(runner,"pil_to_bgr",lambda im:im)
    monkeypatch.setattr(runner,"detect_level_button",lambda *a,**k:SimpleNamespace(level=81))
    skip=Mock(side_effect=AssertionError("must not use fixed skip coordinate for collect"))
    monkeypatch.setattr(runner,"_skip_prompt_level",skip)
    assert runner.skip_completion(native,80,guard=lambda:None) is home
    native.tap.assert_called_once()
    frame,point=native.tap.call_args.args
    assert frame is reward
    assert max(abs(a-b) for a,b in zip(point,(490,1380)))<=4
    skip.assert_not_called()


def test_skip_completion_refuses_changed_reward_level(monkeypatch):
    from unittest.mock import Mock
    from wordscaper.device import runner

    reward=_screen()
    native=Mock()
    native.capture.return_value=reward
    monkeypatch.setattr(runner,"detect_circled_close",lambda *a:None)
    monkeypatch.setattr(runner,"collect_completion",lambda *a:(81,(360,1223)))
    assert runner.skip_completion(native,80,guard=lambda:None) is None
    native.tap.assert_not_called()


def test_transition_probes_expected_level_before_repeating_reward_ocr(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from wordscaper.device import runner

    result, home = (Image.new("RGB", (720, 1561)) for _ in range(2))
    native = Mock()
    native.capture.side_effect = [result, home]
    reward = Mock(return_value=None)
    monkeypatch.setattr(runner, "collect_completion", reward)
    monkeypatch.setattr(runner, "_skip_prompt_level", lambda *a: 147)
    monkeypatch.setattr(runner, "detect_circled_close", lambda *a: None)
    button = Mock(return_value=SimpleNamespace(level=148))
    monkeypatch.setattr(runner, "detect_level_button", button)
    assert runner.skip_completion(native, 147, guard=lambda: None, perpetual=True) is home
    reward.assert_called_once_with(result, None)
    # The single tap skipped the results. A changed level must never be opened.
    native.capture.side_effect = [home]
    button.return_value = SimpleNamespace(level=149)
    import pytest
    with pytest.raises(ValueError, match="Level button changed"):
        runner.open_level_if_visible(native, home, guard=lambda: None,
                                     button=SimpleNamespace(level=148))
    native.tap.assert_called_once()
