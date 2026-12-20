import tempfile
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import patch

import dns.message
import dns.query
import dns.rcode
import dns.rrset

from adblock import (Filter, UDPServer, UDPHandler, TCPServer, TCPHandler,
                     atomic_json, local_ip, rules, suffix_match, verify_tailnet_bind)


class DNSFilterTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.state = Path(self.temp.name)
        self.forwarded = []
        self.engine = Filter({"ads.example", "tracker.example"}, {"safe.ads.example"},
                             self.state, self.forward)
        atomic_json(self.state / "control.json", {"mode": "on"})

    def tearDown(self):
        self.temp.cleanup()

    def forward(self, query):
        self.forwarded.append(query)
        reply = dns.message.make_response(query)
        reply.answer.append(dns.rrset.from_text(query.question[0].name, 30, "IN", "A", "192.0.2.4"))
        return reply

    def resolve(self, name, kind="A"):
        q = dns.message.make_query(name, kind)
        reply = dns.message.from_wire(self.engine.answer(q.to_wire()))
        self.assertEqual(q.id, reply.id)
        return reply

    def test_suffix_boundaries_all_types(self):
        for kind in ("A", "AAAA", "HTTPS"):
            self.assertEqual(self.resolve("sub.ADS.Example.", kind).rcode(), dns.rcode.NXDOMAIN)
        self.assertFalse(self.forwarded)
        self.assertFalse(suffix_match("notads.example", {"ads.example"}))
        self.assertFalse(suffix_match("ads.example.other", {"ads.example"}))

    def test_allowlist_wins(self):
        self.assertEqual(self.resolve("sub.safe.ads.example").rcode(), dns.rcode.NOERROR)
        self.assertEqual(len(self.forwarded), 1)

    def test_off_and_timed_pause(self):
        path = self.state / "control.json"
        atomic_json(path, {"mode": "off"})
        self.assertEqual(self.resolve("ads.example").rcode(), dns.rcode.NOERROR)
        atomic_json(path, {"mode": "pause", "until": time.time()+5})
        self.assertEqual(self.resolve("ads.example").rcode(), dns.rcode.NOERROR)
        atomic_json(path, {"mode": "pause", "until": time.time()-1})
        self.assertEqual(self.resolve("ads.example").rcode(), dns.rcode.NXDOMAIN)

    def test_failed_upstream_servfail(self):
        def broken(query):
            raise TimeoutError()
        self.engine.forward = broken
        self.assertEqual(self.resolve("example.org").rcode(), dns.rcode.SERVFAIL)
        self.assertEqual(self.engine.snapshot()["counts"]["upstream_errors"], 1)

    def test_cache_ages_ttl_and_preserves_question_and_id(self):
        clock = [100.0]
        self.engine.clock = lambda: clock[0]
        self.assertEqual(self.resolve("example.org").answer[0].ttl, 30)
        clock[0] += 4.2
        reply = self.resolve("EXAMPLE.org")
        self.assertEqual(reply.answer[0].ttl, 25)
        self.assertEqual(reply.question[0].name.to_text(), "EXAMPLE.org.")
        self.assertEqual(len(self.forwarded), 1)
        clock[0] = 130.0
        self.assertEqual(self.resolve("example.org").answer[0].ttl, 30)
        self.assertEqual(len(self.forwarded), 2)

    def test_cache_bounded_and_disabled(self):
        self.engine.cache_size = 2
        for name in ("a.example", "b.example", "c.example", "a.example"):
            self.resolve(name)
        self.assertEqual(len(self.forwarded), 4)
        self.assertEqual(self.engine.snapshot()["cache_entries"], 2)
        self.engine.cache_size = 0
        self.resolve("a.example")
        self.assertEqual(len(self.forwarded), 5)

    def test_cache_does_not_bypass_blocking(self):
        path = self.state / "control.json"
        atomic_json(path, {"mode": "off"})
        self.assertEqual(self.resolve("ads.example").rcode(), dns.rcode.NOERROR)
        atomic_json(path, {"mode": "on"})
        self.assertEqual(self.resolve("ads.example").rcode(), dns.rcode.NXDOMAIN)
        self.assertEqual(len(self.forwarded), 1)

    def test_no_cache_dnssec_or_negative(self):
        for _ in range(2):
            q = dns.message.make_query("example.org", "A", want_dnssec=True)
            self.engine.answer(q.to_wire())
        self.assertEqual(len(self.forwarded), 2)
        calls = []
        def negative(query):
            calls.append(query)
            reply = dns.message.make_response(query)
            reply.set_rcode(dns.rcode.NXDOMAIN)
            return reply
        self.engine.forward = negative
        for _ in range(2):
            self.assertEqual(self.resolve("missing.example").rcode(), dns.rcode.NXDOMAIN)
        self.assertEqual(len(calls), 2)

    def test_reload_success_and_failure_preserve_last_good_rules(self):
        block = self.state / "block.txt"
        allow = self.state / "allow.txt"
        block.write_text("new.example\n")
        allow.write_text("safe.new.example\n")
        self.resolve("new.example")
        self.assertTrue(self.engine.reload_rules(block, allow, "test-1"))
        self.assertEqual(self.engine.snapshot()["cache_entries"], 0)
        self.assertEqual(self.resolve("new.example").rcode(), dns.rcode.NXDOMAIN)
        self.assertEqual(self.resolve("safe.new.example").rcode(), dns.rcode.NOERROR)
        block.write_text("https://invalid.example\n")
        allow.write_text("new.example\n")
        self.assertFalse(self.engine.reload_rules(block, allow, "test-2"))
        self.assertEqual(self.resolve("new.example").rcode(), dns.rcode.NXDOMAIN)
        self.assertFalse(self.engine.snapshot()["last_reload"]["ok"])

    def test_no_client_metadata_forwarded(self):
        import dns.edns
        q = dns.message.make_query("example.org", "A", use_edns=0,
            options=[dns.edns.ECSOption("192.0.2.0", 24)])
        self.engine.answer(q.to_wire())
        self.assertFalse(self.forwarded[-1].options)

    def test_malformed_packets(self):
        self.assertIsNone(self.engine.answer(b"bad"))

    def test_private_bind_and_rules(self):
        for value in ("0.0.0.0", "8.8.8.8", "169.254.1.1"):
            with self.assertRaises(ValueError):
                local_ip(value)
        self.assertEqual(local_ip("192.168.0.22"), "192.168.0.22")
        file = self.state / "rules.txt"
        file.write_text("0.0.0.0 ADs.Example # comment\ntracker.example\n")
        self.assertEqual(rules(file), {"ads.example", "tracker.example"})

    def test_tailnet_is_opt_in_and_requires_verified_local_ip(self):
        with self.assertRaises(ValueError):
            local_ip("100.90.10.20")
        for bad in ("0.0.0.0", "192.168.0.1", "100.128.0.1", "8.8.8.8"):
            with self.assertRaises(ValueError):
                local_ip(bad, tailnet=True)
        self.assertEqual(local_ip("100.90.10.20", tailnet=True), "100.90.10.20")
        with patch("adblock.tailscale_executable", return_value="tailscale"), \
                patch("adblock.subprocess.run") as run:
            run.return_value.stdout = "100.90.10.20\n"
            verify_tailnet_bind("100.90.10.20")
            run.assert_called_once_with(["tailscale", "ip", "-4"], capture_output=True,
                                        text=True, timeout=5, check=True)
            with self.assertRaises(ValueError):
                verify_tailnet_bind("100.90.10.21")
            run.side_effect = FileNotFoundError()
            with self.assertRaises(ValueError):
                verify_tailnet_bind("100.90.10.20")

    def test_real_udp_and_tcp(self):
        with UDPServer(("127.0.0.1", 0), UDPHandler) as udp:
            with TCPServer(udp.server_address, TCPHandler) as tcp:
                for server in (udp, tcp):
                    server.configure(self.engine, ["127.0.0.1"])
                    self.assertFalse(server.verify_request(None, ("127.0.0.2", 5000)))
                workers = [threading.Thread(target=s.serve_forever, daemon=True) for s in (udp,tcp)]
                for worker in workers:
                    worker.start()
                try:
                    for method in (dns.query.udp, dns.query.tcp):
                        reply = method(dns.message.make_query("ads.example", "A"),
                                       "127.0.0.1", port=udp.server_address[1], timeout=2)
                        self.assertEqual(reply.rcode(), dns.rcode.NXDOMAIN)
                        reply = method(dns.message.make_query("example.org", "A"),
                                       "127.0.0.1", port=udp.server_address[1], timeout=2)
                        self.assertEqual(reply.answer[0][0].address, "192.0.2.4")
                finally:
                    for server in (udp,tcp):
                        server.shutdown()


    def test_cli_reload_keeps_listener_and_paused_mode(self):
        block = self.state / "block.txt"
        allow = self.state / "allow.txt"
        block.write_text("first.example\n")
        allow.write_text("# empty allowlist\n")
        # Exercise the real CLI and sockets with a deterministic local upstream.
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        script = """
import adblock, dns.message, dns.rrset
def upstream(query, *args, **kwargs):
    response = dns.message.make_response(query)
    response.answer.append(dns.rrset.from_text(query.question[0].name, 30, 'IN', 'A', '192.0.2.4'))
    return response
adblock.dns.query.https = upstream
adblock.main()
"""
        base = [sys.executable, str(Path(__file__).with_name("adblock.py").resolve()),
                "--state-dir", str(self.state)]
        server = subprocess.Popen([sys.executable, "-c", script, "--state-dir", str(self.state),
                                   "serve", "--port", str(port), "--blocklist", str(block),
                                   "--allowlist", str(allow)], cwd=Path(__file__).resolve().parent,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        def command(*args):
            return subprocess.run(base + list(args), capture_output=True, text=True, timeout=15)
        try:
            deadline = time.monotonic() + 5
            while not (self.state / "status.json").exists() and time.monotonic() < deadline:
                time.sleep(.05)
            result = command("check", "--auto")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("UDP example.com: NOERROR", result.stdout)
            self.assertIn("TCP doubleclick.net: NXDOMAIN", result.stdout)
            def query(name):
                return dns.query.udp(dns.message.make_query(name, "A"), "127.0.0.1",
                                     port=port, timeout=2).rcode()
            self.assertEqual(query("first.example"), dns.rcode.NXDOMAIN)
            self.assertEqual(command("pause", "--seconds", "60").returncode, 0)
            block.write_text("second.example\n")
            result = command("reload")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(query("second.example"), dns.rcode.NOERROR)
            self.assertEqual(command("on").returncode, 0)
            self.assertEqual(query("second.example"), dns.rcode.NXDOMAIN)
            self.assertEqual(query("first.example"), dns.rcode.NOERROR)
            block.write_text("bad://domain\n")
            result = command("reload")
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(query("second.example"), dns.rcode.NXDOMAIN)
            self.assertIsNone(server.poll())  # same server remained alive
        finally:
            server.terminate()
            server.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
