import json
from pathlib import Path
import queue
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from adblock import atomic_json, apply_reconnection, read_json, reconnect_worker, request_shutdown
from auto_discovery import Candidate, device_key, match_device, tailnet_candidates_from_status
from dashboard_core import (confirmed_stop, launch_args, listener_status, saved_setup,
                            set_mode, spawn_listener)
from local_control import exclusive_lock, live_status, set_startup, startup_command


class ReconnectionTest(unittest.TestCase):
    def setUp(self):
        self.key = device_key("lockdown", "paired")
        self.old = Candidate("Phone", "192.168.1.20", "192.168.1.5", self.key)
        self.new = Candidate("Phone", "192.168.1.20", "192.168.1.6", self.key)
        self.other = Candidate("Phone", "192.168.1.20", "192.168.1.7",
                               device_key("lockdown", "different"))

    def test_same_name_is_not_identity(self):
        self.assertEqual(match_device([self.new, self.other], self.key).phone_ip, "192.168.1.6")
        with self.assertRaises(ValueError):
            match_device([self.other], self.key)
        with self.assertRaises(ValueError):
            match_device([self.old, self.new], self.key)
        moved = Candidate("Phone", "192.168.2.20", "192.168.2.5", self.key)
        with self.assertRaises(ValueError):
            match_device([moved], self.key, self.old.pc_ip)

    def test_reauthorize_without_expanding_clients(self):
        servers = [MagicMock(), MagicMock()]
        clients = [self.old.phone_ip, self.old.pc_ip]
        for s in servers:
            s.clients = frozenset(clients)
        self.assertEqual(apply_reconnection({"state": "discovery_unavailable"},
                         self.old.pc_ip, clients, servers, False), clients)
        changed = apply_reconnection({"state": "verified", "phone": self.new.phone_ip},
                                     self.old.pc_ip, clients, servers, False)
        self.assertEqual(changed, ["192.168.1.6", "192.168.1.20"])
        for s in servers:
            self.assertNotIn(self.old.phone_ip, s.clients)
            self.assertEqual(len(s.clients), 2)
        with self.assertRaises(ValueError):
            apply_reconnection({"state": "verified", "phone": "8.8.8.8"},
                               self.old.pc_ip, changed, servers, False)
        self.assertEqual(apply_reconnection({"state": "pc_address_changed", "new_bind": "192.168.2.20"},
                         self.old.pc_ip, changed, servers, False), changed)

    def test_background_discovery_pc_address_warning(self):
        moved = Candidate("Phone", "192.168.2.20", "192.168.2.5", self.key)
        stop, results = threading.Event(), queue.Queue()
        with patch("adblock.discover_candidates", return_value=[moved]):
            worker = threading.Thread(target=reconnect_worker,
                                      args=(self.key, self.old.pc_ip, False, .01, stop, results))
            worker.start()
            try:
                result = results.get(timeout=2)
                self.assertEqual(result, {"state": "pc_address_changed", "new_bind": moved.pc_ip})
            finally:
                stop.set()
                worker.join(2)
            self.assertFalse(worker.is_alive())

    def test_stable_tailnet_id(self):
        status = {"BackendState": "Running", "Self": {"UserID": 8, "TailscaleIPs": ["100.90.0.1"]},
                  "Peer": {"key-rotated": {"ID": "stable", "UserID": 8, "Online": True,
                            "OS": "iOS", "TailscaleIPs": ["100.90.0.2"], "HostName": "Test"}}}
        c = tailnet_candidates_from_status(status)[0]
        self.assertEqual(c.identity, device_key("tailnet", "stable"))


class DashboardCoreTest(unittest.TestCase):
    def test_launch_uses_exact_verified_identity_and_bind(self):
        key = device_key("lockdown", "paired")
        c = Candidate("Phone", "192.168.1.20", "192.168.1.5", key)
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            setup = saved_setup(c, False, False, True)
            args = launch_args(state, setup)
            self.assertIn("--reconnect", args)
            self.assertEqual(args[args.index("--device-key") + 1], key)
            self.assertEqual(args[args.index("--expect-bind") + 1], c.pc_ip)
            self.assertNotIn("--client", args)
            self.assertNotIn("--tailnet", args)
            self.assertNotIn("--managed-list", args)
            with self.assertRaises(ValueError):
                launch_args(state, dict(setup, managed=True))
            with self.assertRaises(ValueError):
                launch_args(state, dict(setup, key="not-verified"))
            atomic_json(state / "status.json", {"running": True, "updated_unix": time.time()})
            with patch("dashboard_core.subprocess.Popen") as popen:
                with self.assertRaises(ValueError):
                    spawn_listener(state, setup)
                popen.assert_not_called()

    def test_control_and_confirmed_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            atomic_json(state / "status.json", {"running": True, "instance_id": "one",
                                                "updated_unix": time.time()})
            self.assertTrue(listener_status(state)["running"])
            set_mode(state, "off")
            self.assertEqual(read_json(state / "control.json", {})["mode"], "off")
            set_mode(state, "pause")
            self.assertGreater(read_json(state / "control.json", {})["until"], time.time())
            with self.assertRaises(ValueError):
                confirmed_stop(state)
            self.assertFalse((state / "stop.json").exists())
            confirmed_stop(state, confirmed=True)
            self.assertEqual(read_json(state / "stop.json", {})["instance_id"], "one")
            atomic_json(state / "status.json", {"running": True, "instance_id": "one",
                                                "updated_unix": time.time() - 6})
            self.assertFalse(listener_status(state)["running"])
            with self.assertRaises(ValueError):
                request_shutdown(state)

    def test_exclusive_state_lock_released(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "listener.lock"
            with exclusive_lock(path):
                with self.assertRaises(ValueError):
                    with exclusive_lock(path):
                        pass
            with exclusive_lock(path):
                pass

    def test_startup_registry_uses_specific_current_user_entry(self):
        fake = MagicMock()
        fake.KEY_SET_VALUE, fake.KEY_QUERY_VALUE = 2, 1
        with patch.dict(sys.modules, {"winreg": fake}):
            set_startup("expected command", True)
            fake.SetValueEx.assert_called_once()
            args = fake.SetValueEx.call_args.args
            self.assertEqual(args[-1], "expected command")
            fake.QueryValueEx.return_value = ("different checkout", 1)
            set_startup("expected command", False)
            fake.DeleteValue.assert_not_called()
            fake.QueryValueEx.return_value = ("expected command", 1)
            set_startup("expected command", False)
            fake.DeleteValue.assert_called_once()

    def test_startup_path_quoting(self):
        with tempfile.TemporaryDirectory(prefix="network ui ") as tmp:
            command = startup_command(sys.executable, Path(tmp)/"dashboard.py", Path(tmp)/"state")
            self.assertIn('"', command)
            self.assertTrue(command.endswith("--startup"))

    def test_graceful_stop_works_with_real_listener(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            script = Path(__file__).with_name("adblock.py").resolve()
            cli = [sys.executable, str(script), "--state-dir", str(state)]
            child = subprocess.Popen(cli + ["serve", "--port", str(port)],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                deadline = time.monotonic() + 7
                while not listener_status(state).get("running") and time.monotonic() < deadline:
                    time.sleep(.05)
                self.assertTrue(listener_status(state)["running"])
                rejected = subprocess.run(cli + ["stop"], capture_output=True, timeout=3)
                self.assertNotEqual(rejected.returncode, 0)
                self.assertIsNone(child.poll())
                request_shutdown(state)
                self.assertEqual(child.wait(timeout=5), 0)
                self.assertFalse(listener_status(state)["running"])
            finally:
                if child.poll() is None:
                    child.terminate()
                    child.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
