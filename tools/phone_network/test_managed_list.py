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
from unittest.mock import patch

import dns.message
import dns.query
import dns.rcode
import dns.rrset

import managed_list
from adblock import Filter, atomic_json, load_rule_sets, managed_refresh_worker


def fixture(first="ads.fixture.test", count=10_000, version="2026.12.20.1"):
    domains = [first] + [f"ad{i}.fixture.test" for i in range(count - 1)]
    return ("# Title: HaGeZi's Multi LIGHT - basic protection\n"
            f"# Version: {version}\n# Number of entries: {count}\n"
            + "\n".join(domains) + "\n").encode()


class ManagedListTest(unittest.TestCase):
    def test_validated_list_and_metadata(self):
        domains, metadata = managed_list.parse_list(fixture())
        self.assertEqual(len(domains), 10_000)
        self.assertIn("ads.fixture.test", domains)
        self.assertEqual(metadata["version"], "2026.12.20.1")

    def test_rejects_partial_wrong_format_or_broad_block(self):
        for invalid in (
                fixture()[:-500], fixture(count=99), fixture("com"),
                fixture("example.com"), fixture("https://host.example"),
                fixture("*.fixture.test"), fixture("192.168.1.1"),
                fixture(version="bad"), fixture("ad0.fixture.test"),
                b"<html>Error</html>"):
            with self.subTest(first=invalid[:120]), self.assertRaises(ValueError):
                managed_list.parse_list(invalid)

    def test_invalid_download_preserves_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            metadata = managed_list.refresh(state, downloader=fixture)
            path = state / managed_list.FILE_NAME
            old = path.read_bytes()
            for invalid in (b"bad", fixture()[:-5]):
                with self.assertRaises(ValueError):
                    managed_list.refresh(state, downloader=lambda: invalid)
                self.assertEqual(path.read_bytes(), old)
            def unavailable():
                raise OSError("offline")
            with self.assertRaises(OSError):
                managed_list.refresh(state, downloader=unavailable)
            self.assertEqual(path.read_bytes(), old)
            self.assertEqual(managed_list.load(state)[1], metadata)

    def test_managed_reload_and_allowlist(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            atomic_json(state / "control.json", {"mode": "on"})
            allow = state / "allow.txt"
            allow.write_text("safe.ads.fixture.test\n")
            managed_list.refresh(state, downloader=fixture)
            block, permitted, metadata = load_rule_sets(None, allow, state, True)
            def upstream(query):
                response = dns.message.make_response(query)
                response.answer.append(dns.rrset.from_text(query.question[0].name, 30,
                                                            "IN", "A", "192.0.2.3"))
                return response
            engine = Filter(block, permitted, state, upstream, managed_metadata=metadata)
            def resolve(domain, source="phone"):
                return dns.message.from_wire(engine.answer(
                    dns.message.make_query(domain, "A").to_wire(), source=source)).rcode()
            self.assertEqual(resolve("child.ads.fixture.test"), dns.rcode.NXDOMAIN)
            self.assertEqual(resolve("safe.ads.fixture.test"), dns.rcode.NOERROR)
            self.assertEqual(resolve("example.com", "pc"), dns.rcode.NOERROR)
            self.assertEqual(resolve("example.com", "phone"), dns.rcode.NOERROR)
            self.assertEqual(engine.snapshot()["counts_by_source"],
                             {"phone": {"blocked": 1, "forwarded": 1, "cache_hits": 1},
                              "pc": {"forwarded": 1}, "remote": {}})
            managed_list.refresh(state, downloader=lambda: fixture("new.fixture.test"))
            self.assertTrue(engine.reload_rules(None, allow, "latest", managed=True))
            self.assertEqual(resolve("new.fixture.test"), dns.rcode.NXDOMAIN)
            self.assertEqual(resolve("ads.fixture.test"), dns.rcode.NOERROR)
            (state / managed_list.FILE_NAME).write_bytes(b"truncated")
            self.assertFalse(engine.reload_rules(None, allow, "bad", managed=True))
            self.assertEqual(resolve("new.fixture.test"), dns.rcode.NXDOMAIN)

    def test_background_update_reports_and_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            stop, results = threading.Event(), queue.Queue()
            metadata = {"source": managed_list.SOURCE, "entries": 10_000, "version": "1"}
            for error in (None, OSError("offline")):
                stop.clear()
                with patch("managed_list.refresh", return_value=metadata, side_effect=error):
                    worker = threading.Thread(target=managed_refresh_worker,
                                              args=(state, 24, stop, results))
                    worker.start()
                    try:
                        report = results.get(timeout=3)
                        self.assertEqual(report["ok"], error is None)
                    finally:
                        stop.set()
                        worker.join(timeout=3)
                    self.assertFalse(worker.is_alive())

    def test_cli_managed_listener_live_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            managed_list.refresh(state, downloader=fixture)
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            path = Path(__file__).resolve().parent
            script = """
import adblock, dns.message, dns.rrset
def upstream(query, *args, **kwargs):
    reply = dns.message.make_response(query)
    reply.answer.append(dns.rrset.from_text(query.question[0].name, 30, 'IN', 'A', '192.0.2.4'))
    return reply
adblock.dns.query.https = upstream
adblock.main()
"""
            base = [sys.executable, str(path / "adblock.py"), "--state-dir", str(state)]
            server = subprocess.Popen([sys.executable, "-c", script, "--state-dir", str(state),
                "serve", "--port", str(port), "--managed-list", "--refresh-hours", "0"],
                cwd=path, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            def command(*args):
                return subprocess.run(base + list(args), capture_output=True, text=True, timeout=20)
            try:
                deadline = time.monotonic() + 7
                while not (state / "status.json").exists() and time.monotonic() < deadline:
                    time.sleep(.05)
                result = command("check", "--auto", "--blocked-domain", "ads.fixture.test")
                self.assertEqual(result.returncode, 0, result.stderr)
                time.sleep(1.1)
                snapshot = json.loads(command("status").stdout)
                self.assertEqual(snapshot["managed_list"]["entries"], 10_000)
                self.assertEqual(snapshot["counts_by_source"]["pc"]["blocked"], 2)
                self.assertEqual(snapshot["counts_by_source"]["phone"], {})
                managed_list.refresh(state, downloader=lambda: fixture("new.fixture.test"))
                result = command("reload")
                self.assertEqual(result.returncode, 0, result.stderr)
                result = command("check", "--auto", "--blocked-domain", "new.fixture.test")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIsNone(server.poll())
            finally:
                server.terminate()
                server.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
