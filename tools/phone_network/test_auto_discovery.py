import argparse
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from adblock import (DEFAULT_PORT, atomic_json, prepare_check_args,
                     prepare_serve_args)
from auto_discovery import (Candidate, choose_candidate, discover_mobdev2,
                            discover_remote, on_link_source,
                            tailnet_candidates_from_status)


class DiscoveryTest(unittest.TestCase):
    def test_route_picks_correct_adapter(self):
        interfaces = [("169.254.83.107", 16), ("192.168.1.20", 24),
                      ("10.0.0.8", 24)]
        self.assertEqual(on_link_source("192.168.1.106", lambda _: "192.168.1.20",
                                        interfaces), "192.168.1.20")
        for bad in ("169.254.83.107", "10.0.0.8", "8.8.8.8", "192.168.1.106"):
            self.assertIsNone(on_link_source("192.168.1.106", lambda _: bad, interfaces))
        for bad in ("8.8.8.8", "169.254.1.5", "192.168.1.255", "192.168.1.0",
                    "192.168.2.5", "fe80::1234"):
            self.assertIsNone(on_link_source(bad, lambda _: "192.168.1.20", interfaces))
        self.assertIsNone(on_link_source("192.168.1.106", Mock(side_effect=OSError),
                                         interfaces))

    def test_requires_explicit_choice_when_multiple(self):
        a = Candidate("Alice", "192.168.1.20", "192.168.1.5")
        b = Candidate("Bob", "192.168.1.20", "192.168.1.6")
        prompt = Mock(return_value="2")
        self.assertEqual(choose_candidate([b, a, a], prompt, Mock()), b)
        prompt.assert_called_once()
        for value in ("0", "99", "wrong"):
            with self.assertRaises(ValueError):
                choose_candidate([a, b], Mock(return_value=value), Mock())
        with self.assertRaises(ValueError):
            choose_candidate([])
        prompt.reset_mock()
        self.assertEqual(choose_candidate([a, a], prompt), a)
        prompt.assert_not_called()

    def test_tailnet_ownership_filter(self):
        peer = dict(UserID=7, Online=True, OS="iOS", TailscaleIPs=["100.90.0.2"],
                    HostName="Phone")
        peers = {"good": peer}
        for i, change in enumerate((dict(UserID=9), dict(AltSharerUserID=8),
                                    dict(Tags=["tag:device"]), dict(Online=False),
                                    dict(OS="windows"), dict(TailscaleIPs=["192.168.1.2"]),
                                    dict(TailscaleIPs=["100.90.0.1"]))):
            peers[str(i)] = dict(peer, **change)
        status = dict(BackendState="Running", Self=dict(UserID=7, TailscaleIPs=["100.90.0.1"]),
                      Peer=peers)
        self.assertEqual(tailnet_candidates_from_status(status),
                         [Candidate("Phone", "100.90.0.1", "100.90.0.2")])
        for bad in (dict(status, BackendState="Stopped"),
                    dict(status, Self=dict(UserID=0, TailscaleIPs=["100.90.0.1"])),
                    dict(status, Peer={"other": dict(peer, UserID=9)})):
            with self.assertRaises(ValueError):
                tailnet_candidates_from_status(bad)


class PairingTest(unittest.IsolatedAsyncioTestCase):
    def client(self, paired=True, kind="iPhone", identifier="known"):
        return SimpleNamespace(paired=paired, udid=identifier,
                               short_info=dict(DeviceClass=kind, DeviceName="Test phone",
                                               UniqueDeviceID=identifier),
                               close=AsyncMock())

    async def test_only_paired_iphone_on_private_route(self):
        clients = [self.client(), self.client(paired=False), self.client(kind="iPad"),
                   self.client()]
        async def get_lockdowns(**kwargs):
            self.assertEqual(kwargs, dict(only_paired=True, timeout=4))
            for address, client in zip(["192.168.1.5", "192.168.1.6", "192.168.1.7",
                                        "169.254.0.5"], clients):
                yield address, client
        browse = AsyncMock()
        create = AsyncMock()
        found = await discover_mobdev2(get_lockdowns, browse, create,
                                        lambda _: "192.168.1.20")
        self.assertEqual(found, [Candidate("Test phone", "192.168.1.20", "192.168.1.5")])
        for client in clients:
            client.close.assert_awaited_once()
        browse.assert_not_awaited()
        create.assert_not_awaited()

    async def test_ipv6_mapping_reauthenticates_exact_identity(self):
        original = self.client()
        verified = self.client()
        async def get_lockdowns(**kwargs):
            yield "fe80::1234%4", original
        browse = AsyncMock(return_value=[
            SimpleNamespace(addresses=[SimpleNamespace(ip="fe80::1234"),
                                        SimpleNamespace(ip="192.168.1.5")]),
            SimpleNamespace(addresses=[SimpleNamespace(ip="fe80::9999"),
                                        SimpleNamespace(ip="192.168.1.9")])])
        create = AsyncMock(return_value=verified)
        result = await discover_mobdev2(get_lockdowns, browse, create,
                                        lambda _: "192.168.1.20")
        self.assertEqual(result, [Candidate("Test phone", "192.168.1.20", "192.168.1.5")])
        create.assert_awaited_once_with(hostname="192.168.1.5", udid="known")
        original.close.assert_awaited_once()
        verified.close.assert_awaited_once()
        for wrong in (self.client(identifier="other"), self.client(paired=False)):
            create.return_value = wrong
            self.assertEqual(await discover_mobdev2(get_lockdowns, browse, create,
                                                    lambda _: "192.168.1.20"), [])
            wrong.close.assert_awaited_once()

    async def test_remote_pairing_filters_and_closes_all(self):
        def service(model, address):
            return SimpleNamespace(remote_device_model=model, hostname=address,
                                   handshake_info={"peerDeviceInfo": {"name": "Phone"}},
                                   close=AsyncMock())
        services = [service("iPhone15,4", "192.168.1.5"), service("iPad", "192.168.1.7"),
                    service("iPhone15,4", "169.254.1.5")]
        get = AsyncMock(return_value=services)
        self.assertEqual(await discover_remote(get, lambda _: "192.168.1.20"),
                         [Candidate("Phone", "192.168.1.20", "192.168.1.5")])
        get.assert_awaited_once_with(bonjour_timeout=4, first_address_only=False)
        for device in services:
            device.close.assert_awaited_once()


class AutoCliTest(unittest.TestCase):
    def test_auto_serve_defaults_and_conflicts(self):
        def args(**kwargs):
            return argparse.Namespace(**(dict(auto=True, bind=None, client=[],
                                               port=None, tailnet=False) | kwargs))
        with patch("adblock.discover", return_value=Candidate(
                "Phone", "192.168.1.20", "192.168.1.5")) as discover:
            resolved = prepare_serve_args(args())
            self.assertEqual(resolved.bind, "192.168.1.20")
            self.assertEqual(resolved.client, ["192.168.1.5", "192.168.1.20"])
            self.assertEqual(resolved.port, 53)
            discover.assert_called_once_with(tailnet=False)
            self.assertEqual(prepare_serve_args(args(port=10553)).port, 10553)
            before = discover.call_count
            for bad in (args(bind="192.168.1.2"), args(client=["192.168.1.5"]),
                        args(port=0)):
                with self.assertRaises(ValueError):
                    prepare_serve_args(bad)
            self.assertEqual(discover.call_count, before)
            manual = prepare_serve_args(args(auto=False))
            self.assertEqual((manual.bind, manual.port), ("127.0.0.1", DEFAULT_PORT))
            self.assertEqual(discover.call_count, before)

    def test_auto_check_fresh_status_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            path = state / "status.json"
            def args(**kwargs):
                return argparse.Namespace(**(dict(auto=True, server=None, port=None,
                    tailnet=False, state_dir=state) | kwargs))
            fresh = dict(running=True, bind="100.90.0.1", port=53,
                         updated_unix=time.time(), transport="tailnet")
            atomic_json(path, fresh)
            resolved = prepare_check_args(args())
            self.assertEqual((resolved.server, resolved.port, resolved.tailnet),
                             ("100.90.0.1", 53, True))
            for invalid in (args(server="127.0.0.1"), args(port=53), args(tailnet=True)):
                with self.assertRaises(ValueError):
                    prepare_check_args(invalid)
            for bad in (dict(fresh, updated_unix=time.time()-10),
                        dict(fresh, running=False), dict(fresh, port=0)):
                atomic_json(path, bad)
                with self.assertRaises(ValueError):
                    prepare_check_args(args())
            manual = prepare_check_args(args(auto=False))
            self.assertEqual((manual.server, manual.port), ("127.0.0.1", DEFAULT_PORT))


if __name__ == "__main__":
    unittest.main()
