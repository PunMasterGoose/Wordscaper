import tempfile
from pathlib import Path
import threading
import time
import unittest

import dns.message
import dns.query
import dns.rcode
import dns.rrset

from adblock import (Filter, UDPServer, UDPHandler, TCPServer, TCPHandler,
                     atomic_json, local_ip, rules, suffix_match)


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


if __name__ == "__main__":
    unittest.main()
