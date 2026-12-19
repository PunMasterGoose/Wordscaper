from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from wordscaper.device.native_ios import NativeIOS, PauseRequested


def replay(n, fast):
    device = NativeIOS(None, None, None, ("start", "move", "end"))
    device.send = Mock()
    with patch("wordscaper.device.native_ios.time.sleep") as sleep:
        device.swipe_points(SimpleNamespace(size=(720,1561)),
                            [(100+i*80,1100+200*(i%2)) for i in range(n)],fast=fast)
    return device.send.call_args_list, [c.args[0] for c in sleep.call_args_list]


@pytest.mark.parametrize("n",range(3,8))
def test_first_attempt_preserves_path_and_endpoint_holds(n,monkeypatch):
    monkeypatch.delenv("WORDSCAPER_CLASSIC",raising=False)
    events,original = replay(n,False)
    quick,delays = replay(n,True)
    assert events == quick
    assert delays[:2] == original[:2] == [.07,.07]
    assert delays[-2] == original[-2] == .10
    assert sum(original)-sum(delays) == pytest.approx(.1+.2*min(.70,max(.42,.14*(n-1))))
    monkeypatch.setenv("WORDSCAPER_CLASSIC","1")
    assert replay(n,True) == (events,original)


def test_fast_pause_releases_touch():
    device = NativeIOS(None,None,None,("start","move","end"))
    device.send = Mock()
    with patch("wordscaper.device.native_ios.time.sleep"), pytest.raises(PauseRequested):
        device.swipe_points(SimpleNamespace(size=(720,1561)),[(120,220),(240,320)],
                            fast=True,guard=Mock(side_effect=[None,None,None,PauseRequested()]))
    assert device.send.call_args.args[1] == "end"
