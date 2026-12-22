"""Offline tests for opt-in, listener lifecycle, and bot startup."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import bot_config
import bot_start
from adblock import atomic_json

SETUP = {"key": "a" * 64, "bind": "192.168.1.10", "tailnet": False,
         "managed": False, "reconnect": True}
LIVE = {"running": True, "bind": SETUP["bind"], "port": 53,
        "transport": "local", "clients": ["192.168.1.11", SETUP["bind"]],
        "filter_enabled": True, "allow_rules": 0}


class BotStartTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.state = Path(self.tmp.name)
        atomic_json(self.state / "dashboard.json", {"last_setup": SETUP})

    def test_registration_explicit_and_owned(self):
        cfg = self.state / "registration.json"
        self.assertFalse(bot_config.bot_start_enabled(self.state, cfg))
        with self.assertRaises(ValueError):
            bot_config.set_bot_start(self.state, True, None, cfg)
        bot_config.set_bot_start(self.state, True, SETUP, cfg)
        self.assertTrue(bot_config.bot_start_enabled(self.state, cfg))
        bot_config.set_bot_start(self.state / "other", False, path=cfg)
        self.assertTrue(bot_config.bot_start_enabled(self.state, cfg))
        bot_config.set_bot_start(self.state, False, path=cfg)
        self.assertFalse(bot_config.bot_start_enabled(self.state, cfg))

    @patch("bot_start.run_cli", return_value="DNS OK")
    @patch("bot_start.spawn_listener")
    @patch("bot_start.listener_status", return_value=LIVE)
    def test_reuses_listener(self, status, spawn, check):
        bot_start.ensure_ready(self.state)
        spawn.assert_not_called()
        check.assert_called_once_with(self.state, "check", "--auto", timeout=20)

    @patch("bot_start.run_cli", return_value="DNS OK")
    @patch("bot_start.spawn_listener")
    @patch("bot_start.listener_status", side_effect=[{"running": False}, LIVE])
    def test_starts_saved_listener(self, status, spawn, check):
        bot_start.ensure_ready(self.state)
        spawn.assert_called_once_with(self.state, SETUP)
        check.assert_called_once()

    @patch("bot_start.run_cli", return_value="DNS OK")
    @patch("bot_start.spawn_listener")
    @patch("bot_start.listener_status", return_value={**LIVE, "filter_enabled": False})
    def test_paused_listener_is_not_reenabled(self, status, spawn, check):
        bot_start.ensure_ready(self.state)
        spawn.assert_not_called()
        check.assert_called_once_with(self.state, "check", "--auto", "--connectivity-only", timeout=20)

    @patch("bot_start.run_cli")
    @patch("bot_start.spawn_listener")
    @patch("bot_start.listener_status", return_value={**LIVE, "transport": "tailnet"})
    def test_rejects_mismatch(self, status, spawn, check):
        with self.assertRaises(ValueError):
            bot_start.ensure_ready(self.state)
        spawn.assert_not_called()
        check.assert_not_called()

    @patch("bot_start.run_cli")
    @patch("bot_start.spawn_listener", return_value=MagicMock(poll=lambda: None))
    @patch("bot_start.listener_status", return_value={"running": False})
    def test_timeout_never_terminates_listener(self, status, spawn, check):
        with self.assertRaises(ValueError):
            bot_start.ensure_ready(self.state, wait_seconds=0)
        spawn.return_value.terminate.assert_not_called()
        spawn.return_value.kill.assert_not_called()
        check.assert_not_called()

    @patch("bot_start.run_cli", return_value="DNS OK")
    @patch("bot_start.spawn_listener")
    @patch("bot_start.listener_status")
    def test_autolaunch_enables_paused_listener_and_checks_dns(self, status, spawn, run):
        off = {**LIVE, "filter_enabled": False}
        status.side_effect = [off, LIVE, LIVE]
        bot_start.ensure_ready(self.state, enable_filter=True)
        spawn.assert_not_called()
        self.assertEqual([c.args for c in run.call_args_list],
                         [(self.state,"on"),(self.state,"check","--auto")])

    @patch("bot_start.run_cli", return_value="DNS OK")
    @patch("bot_start.listener_status", return_value=LIVE)
    def test_autolaunch_reuses_enabled_listener(self, status, run):
        bot_start.ensure_ready(self.state, enable_filter=True)
        run.assert_called_once_with(self.state,"check","--auto",timeout=20)

    @patch("bot_start.run_cli", return_value="DNS OK")
    @patch("bot_start.listener_status")
    def test_autolaunch_rejects_listener_change(self, status, run):
        status.side_effect = [{**LIVE, "filter_enabled": False},
                              {**LIVE, "transport": "tailnet"}]
        with self.assertRaises(ValueError):
            bot_start.ensure_ready(self.state, enable_filter=True)
        run.assert_called_once_with(self.state,"on",timeout=20)

    @patch("bot_start.run_cli", return_value="DNS OK")
    @patch("bot_start.listener_status")
    def test_autolaunch_rejects_filter_off_after_check(self, status, run):
        status.side_effect = [LIVE, {**LIVE, "filter_enabled": False}]
        with self.assertRaises(ValueError):
            bot_start.ensure_ready(self.state, enable_filter=True)
        run.assert_called_once_with(self.state,"check","--auto",timeout=20)
