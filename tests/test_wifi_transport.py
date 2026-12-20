from types import SimpleNamespace

import pytest

from wordscaper.device.native_ios import native_tunnel_options


class CurrentTunnel:
    def __init__(self, serial=None, remotepairing_fallback=True, autopair=True, remotepairing=False):
        pass


class OldTunnel:
    def __init__(self, serial=None, remotepairing_fallback=True):
        pass


def test_usb_defaults_unchanged():
    args = SimpleNamespace(ios_udid=None)
    assert native_tunnel_options(args, OldTunnel) == {
        "serial": None, "remotepairing_fallback": False}


def test_wifi_is_explicit_and_does_not_autopair():
    args = SimpleNamespace(ios_udid="paired-phone", ios_transport="wifi")
    assert native_tunnel_options(args, CurrentTunnel) == {
        "serial": "paired-phone", "remotepairing_fallback": False,
        "remotepairing": True, "autopair": False}


def test_wifi_needs_device_and_compatible_library():
    with pytest.raises(ValueError, match="requires --udid"):
        native_tunnel_options(SimpleNamespace(ios_udid=None, ios_transport="wifi"), CurrentTunnel)
    with pytest.raises(ValueError, match="does not support"):
        native_tunnel_options(SimpleNamespace(ios_udid="phone", ios_transport="wifi"), OldTunnel)
