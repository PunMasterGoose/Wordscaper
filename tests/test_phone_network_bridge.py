import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from wordscaper.phone_network_bridge import preflight


class BridgeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.registration = self.directory / "config.json"
        self.launcher = self.directory / "bot_start.py"
        self.launcher.touch()
        self.launcher.with_name("adblock.py").touch()
        self.cfg = {"schema": 1, "enabled": True, "python": sys.executable,
                    "launcher": str(self.launcher), "state_dir": str(self.directory)}

    def write(self, cfg):
        self.registration.write_text(json.dumps(cfg), encoding="utf-8")

    @patch("wordscaper.phone_network_bridge.subprocess.run")
    def test_missing_disabled_or_explicit_skip(self, run):
        self.assertTrue(preflight(registration=self.registration))
        self.write({"schema": 1, "enabled": False})
        self.assertTrue(preflight(registration=self.registration))
        self.write(self.cfg)
        self.assertTrue(preflight(skip=True, registration=self.registration))
        run.assert_not_called()

    @patch("wordscaper.phone_network_bridge.subprocess.run")
    def test_registered_dispatch(self, run):
        self.write(self.cfg)
        run.return_value.returncode = 0
        self.assertTrue(preflight(registration=self.registration))
        run.assert_called_once_with([sys.executable, str(self.launcher), "--state-dir", str(self.directory)],
                                    stdin=subprocess.DEVNULL, timeout=180, check=False)
        run.return_value.returncode = 1
        self.assertFalse(preflight(registration=self.registration))

    @patch("wordscaper.phone_network_bridge.subprocess.run")
    def test_stale_missing_or_invalid_registration(self, run):
        self.write({**self.cfg, "launcher": "relative/bot_start.py"})
        self.assertFalse(preflight(registration=self.registration))
        self.registration.write_text("{broken")
        self.assertFalse(preflight(registration=self.registration))
        run.assert_not_called()

    @patch("wordscaper.phone_network_bridge.subprocess.run", side_effect=subprocess.TimeoutExpired("test", 180))
    def test_timeout(self, run):
        self.write(self.cfg)
        self.assertFalse(preflight(registration=self.registration))

    @patch("wordscaper.phone_network_bridge.subprocess.run")
    def test_autolaunch_explicitly_enables_registered_filter(self, run):
        self.write(self.cfg)
        run.return_value.returncode = 0
        self.assertTrue(preflight(registration=self.registration, enable_filter=True))
        run.assert_called_once_with([sys.executable, str(self.launcher), "--state-dir", str(self.directory),
                                     "--enable-filter"], stdin=subprocess.DEVNULL, timeout=180, check=False)

    @patch("wordscaper.phone_network_bridge.subprocess.run")
    def test_autolaunch_requires_registration_unless_skipped(self, run):
        self.assertFalse(preflight(registration=self.registration, enable_filter=True))
        self.write({"schema": 1, "enabled": False})
        self.assertFalse(preflight(registration=self.registration, enable_filter=True))
        self.assertTrue(preflight(registration=self.registration, enable_filter=True, skip=True))
        run.assert_not_called()
