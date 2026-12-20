"""Opt-in LAN DNS filter. No device changes, traffic interception, or query logs."""
import argparse
from collections import Counter
import ipaddress
import json
import os
from pathlib import Path
import socketserver
import struct
import tempfile
import threading
import time

import dns.flags
import dns.message
import dns.name
import dns.opcode
import dns.query
import dns.rcode
import dns.rdataclass
import dns.rdatatype

DEFAULT_STATE = Path.home() / ".phone-network"
DEFAULT_BLOCK = frozenset(("doubleclick.net", "googlesyndication.com",
                           "googleadservices.com", "adnxs.com", "adform.net",
                           "adsrvr.org", "advertising.com"))
RFC1918 = tuple(ipaddress.ip_network(n) for n in
                ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))


def local_ip(value):
    ip = ipaddress.IPv4Address(value)
    if ip.is_loopback or any(ip in net for net in RFC1918):
        return str(ip)
    raise ValueError("Use a specific loopback or private LAN IPv4 address.")


def normalized(value):
    name = dns.name.from_text(value.strip()).canonicalize()
    if len(name.labels) < 3:
        raise ValueError("Domain rules need at least two labels.")
    return name.to_text(omit_final_dot=True)


def rules(path):
    """Accept exact/suffix domain rules and ordinary hosts-file entries."""
    if not path:
        return frozenset()
    result = set()
    for i, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.split("#", 1)[0].split()
        if not fields:
            continue
        if len(fields) > 1:
            try:
                ipaddress.ip_address(fields[0])
            except ValueError as exc:
                raise ValueError(f"{path}:{i}: expected domain or hosts entry") from exc
            fields = fields[1:]
        for name in fields:
            if name.lower().rstrip(".") in ("localhost", "localhost.localdomain", "broadcasthost",
                                              "ip6-localhost", "ip6-loopback", "ip6-allnodes", "ip6-allrouters"):
                continue
            if any(c in name for c in "/:*|^@"):
                raise ValueError(f"{path}:{i}: unsupported rule syntax")
            result.add(normalized(name))
    return frozenset(result)


def suffix_match(name, entries):
    labels = name.lower().rstrip(".").split(".")
    return any(".".join(labels[i:]) in entries for i in range(len(labels) - 1))


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle)
        for attempt in range(5):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                # Windows readers can temporarily prevent a file replacement.
                if attempt == 4:
                    raise
                time.sleep(0.02 * (attempt + 1))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


class Filter:
    def __init__(self, block, allow, state, forward):
        self.block, self.allow, self.state, self.forward = block, allow, state, forward
        self.lock = threading.Lock()
        self.counts = Counter()
        self.last_request = None

    def enabled(self):
        setting = read_json(self.state / "control.json", {"mode": "off"})
        return setting.get("mode") == "on" or (
            setting.get("mode") == "pause" and time.time() >= setting.get("until", float("inf")))

    def count(self, key):
        with self.lock:
            self.counts[key] += 1
            self.last_request = time.time()

    def snapshot(self):
        with self.lock:
            return {"filter_enabled": self.enabled(), "counts": dict(self.counts),
                    "last_request_unix": self.last_request}

    def answer(self, wire, tcp=False):
        try:
            query = dns.message.from_wire(wire)
        except Exception:
            self.count("invalid")
            return None
        if query.flags & dns.flags.QR:
            return None
        response = dns.message.make_response(query, recursion_available=True)
        def finish(result):
            size = 65535 if tcp else min(1232, max(512, query.payload))
            return result.to_wire(max_size=size, prefer_truncation=True)
        if (query.opcode() != dns.opcode.QUERY or len(query.question) != 1
                or query.question[0].rdclass != dns.rdataclass.IN):
            response.set_rcode(dns.rcode.REFUSED)
            self.count("invalid")
            return finish(response)
        question = query.question[0]
        name = question.name.to_text(omit_final_dot=True)
        if (self.enabled() and not suffix_match(name, self.allow)
                and suffix_match(name, self.block)):
            # NXDOMAIN blocks every record type, including HTTPS/SVCB.
            # No synthetic address, redirect, or long negative TTL.
            response.set_rcode(dns.rcode.NXDOMAIN)
            self.count("blocked")
            return finish(response)
        try:
            # Rebuild query to avoid forwarding client IP metadata (e.g. ECS).
            clean = dns.message.make_query(question.name, question.rdtype,
                                           question.rdclass, use_edns=0,
                                           want_dnssec=bool(query.ednsflags & dns.flags.DO))
            clean.flags |= query.flags & dns.flags.CD
            reply = self.forward(clean)
            if not clean.is_response(reply):
                raise ValueError("Unexpected upstream response")
            reply.id = query.id
            if query.edns < 0:
                if reply.rcode() > 15:
                    reply.set_rcode(dns.rcode.SERVFAIL)
                reply.use_edns(edns=-1)
            self.count("forwarded")
            return finish(reply)
        except Exception:
            response.set_rcode(dns.rcode.SERVFAIL)
            self.count("upstream_errors")
            return finish(response)


class RestrictedServer(socketserver.ThreadingMixIn):
    daemon_threads = True
    allow_reuse_address = False

    def configure(self, engine, clients):
        self.engine = engine
        self.clients = frozenset(clients)
        self.capacity = threading.BoundedSemaphore(32)

    def verify_request(self, request, address):
        return address[0] in self.clients

    def process_request(self, request, address):
        if not self.capacity.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self.capacity.release()
            raise

    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.capacity.release()

    def handle_error(self, request, address):
        # Do not log client queries or arbitrary network payloads.
        self.engine.count("transport_errors")


class UDPServer(RestrictedServer, socketserver.UDPServer):
    pass


class TCPServer(RestrictedServer, socketserver.TCPServer):
    pass


class UDPHandler(socketserver.BaseRequestHandler):
    def handle(self):
        wire, sock = self.request
        result = self.server.engine.answer(wire)
        if result is not None:
            sock.sendto(result, self.client_address)


def read_exact(sock, length):
    result = bytearray()
    while len(result) < length:
        chunk = sock.recv(length - len(result))
        if not chunk:
            return None
        result.extend(chunk)
    return bytes(result)


class TCPHandler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(5)
        for _ in range(20):
            prefix = read_exact(self.request, 2)
            if prefix is None:
                return
            length = struct.unpack("!H", prefix)[0]
            if length < 12:
                return
            wire = read_exact(self.request, length)
            if wire is None:
                return
            reply = self.server.engine.answer(wire, tcp=True)
            if reply is None:
                return
            self.request.sendall(struct.pack("!H", len(reply)) + reply)


def serve(args):
    bind = local_ip(args.bind)
    clients = [local_ip(s) for s in args.client]
    if not clients and not ipaddress.ip_address(bind).is_loopback:
        raise ValueError("--client PHONE_IP is required for LAN access")
    if not 1 <= args.port <= 65535:
        raise ValueError("Invalid DNS port")
    clients = clients or [bind]
    block = DEFAULT_BLOCK | rules(args.blocklist)
    allow = rules(args.allowlist)
    def upstream(query):
        # TLS certificate verification is on. No system DNS bootstrap required.
        # Explicit upstream: the PC sends unblocked domains to Cloudflare.
        return dns.query.https(query, "https://cloudflare-dns.com/dns-query",
                               bootstrap_address="1.1.1.1", timeout=4)
    engine = Filter(block, allow, args.state_dir, upstream)
    # Both sockets must be available before publishing service state.
    with UDPServer((bind, args.port), UDPHandler) as udp, TCPServer((bind, args.port), TCPHandler) as tcp:
        for server in (udp, tcp):
            server.configure(engine, clients)
        atomic_json(args.state_dir / "control.json",
                    {"mode": "off" if args.start_off else "on"})
        workers = [threading.Thread(target=s.serve_forever, daemon=True) for s in (udp, tcp)]
        for worker in workers:
            worker.start()
        print(f"DNS filter listening on {bind}:{args.port}; allowed: {', '.join(clients)}")
        print("Keep this running while your phone uses it. Restore Automatic DNS before stopping.")
        try:
            status_error = False
            while True:
                try:
                    atomic_json(args.state_dir / "status.json",
                                {**engine.snapshot(), "running": True, "updated_unix": time.time(),
                                 "bind": bind, "port": args.port, "block_rules": len(block),
                                 "allow_rules": len(allow)})
                    status_error = False
                except OSError as exc:
                    if not status_error:
                        print(f"Status file unavailable (DNS continues): {exc}", flush=True)
                    status_error = True
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            for server in (udp, tcp):
                server.shutdown()
            try:
                atomic_json(args.state_dir / "status.json",
                            {**engine.snapshot(), "running": False, "updated_unix": time.time()})
            except OSError:
                pass  # status command also detects stale heartbeat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("serve")
    run.add_argument("--bind", default="127.0.0.1")
    run.add_argument("--port", type=int, default=5353)
    run.add_argument("--client", action="append", default=[])
    run.add_argument("--blocklist", type=Path)
    run.add_argument("--allowlist", type=Path)
    run.add_argument("--start-off", action="store_true")
    sub.add_parser("on")
    sub.add_parser("off")
    pause = sub.add_parser("pause")
    pause.add_argument("--seconds", type=int, default=120)
    sub.add_parser("status")
    check = sub.add_parser("check", help="Check ordinary and filtered DNS over UDP and TCP")
    check.add_argument("--server", default="127.0.0.1")
    check.add_argument("--port", type=int, default=5353)
    args = parser.parse_args()
    try:
        if args.command == "serve":
            serve(args)
        elif args.command == "check":
            server = local_ip(args.server)
            success = True
            for method in (dns.query.udp, dns.query.tcp):
                for name, expected in (("example.com", dns.rcode.NOERROR),
                                       ("doubleclick.net", dns.rcode.NXDOMAIN)):
                    reply = method(dns.message.make_query(name, "A"),
                                   server, port=args.port, timeout=6)
                    print(f"{method.__name__.upper()} {name}: {dns.rcode.to_text(reply.rcode())}")
                    success &= reply.rcode() == expected
            if not success:
                parser.exit(1, "DNS check failed; do not change your phone DNS yet.\n")
        elif args.command == "status":
            data = read_json(args.state_dir / "status.json", {"running": False})
            if time.time() - data.get("updated_unix", 0) > 5:
                data["running"] = False
            print(json.dumps(data, indent=2))
        else:
            setting = {"mode": args.command}
            if args.command == "pause":
                if not 1 <= args.seconds <= 86400:
                    raise ValueError("Pause must be between 1 and 86400 seconds")
                setting["until"] = time.time() + args.seconds
            atomic_json(args.state_dir / "control.json", setting)
            print("Filter setting saved; DNS service remains running.")
    except (ValueError, OSError, dns.exception.DNSException) as exc:
        parser.exit(1, f"Phone Network: {exc}\n")


if __name__ == "__main__":
    main()
