"""Opt-in LAN DNS filter. No device changes, traffic interception, or query logs."""
import argparse
from collections import Counter, OrderedDict
import ipaddress
import json
import math
import os
from pathlib import Path
import queue
import socketserver
import struct
import subprocess
import tempfile
import threading
import time
import uuid

import dns.exception
import dns.flags
import dns.message
import dns.name
import dns.opcode
import dns.query
import dns.rcode
import dns.rdataclass
import dns.rdatatype
from auto_discovery import (discover, discover_candidates, match_device,
                            tailscale_executable, RFC1918, TAILNET_RANGE)
from local_control import exclusive_lock, live_status
import managed_list

DEFAULT_STATE = Path.home() / ".phone-network"
# Avoid UDP 5353 (mDNS/Bonjour), which can be reserved on Windows.
DEFAULT_PORT = 10553
DEFAULT_BLOCK = frozenset(("doubleclick.net", "googlesyndication.com",
                           "googleadservices.com", "adnxs.com", "adform.net",
                           "adsrvr.org", "advertising.com"))


def local_ip(value, tailnet=False):
    ip = ipaddress.IPv4Address(value)
    if tailnet:
        if ip in TAILNET_RANGE:
            return str(ip)
        raise ValueError("Tailnet mode requires an explicit Tailscale IPv4 (100.64.0.0/10).")
    if ip.is_loopback or any(ip in net for net in RFC1918):
        return str(ip)
    raise ValueError("Use a specific loopback or private LAN IPv4 address.")


def verify_tailnet_bind(bind):
    """Reject arbitrary carrier-grade NAT addresses; bind only our Tailscale IP."""
    try:
        result = subprocess.run([tailscale_executable(), "ip", "-4"], capture_output=True,
                                text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Cannot verify the Tailscale adapter. Install/connect Tailscale "
                         "and make its CLI available on PATH first.") from exc
    if bind not in result.stdout.split():
        raise ValueError("--bind must match this PC's own `tailscale ip -4` address.")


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
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else default
    except (OSError, ValueError):
        return default


def load_rule_sets(blocklist, allowlist, state, managed=False):
    managed_rules, metadata = managed_list.load(state) if managed else (frozenset(), None)
    return DEFAULT_BLOCK | rules(blocklist) | managed_rules, rules(allowlist), metadata


class Filter:
    def __init__(self, block, allow, state, forward, cache_size=2048, clock=time.monotonic,
                 managed_metadata=None):
        self.block, self.allow, self.state, self.forward = block, allow, state, forward
        self.lock = threading.Lock()
        self.counts = Counter()
        self.counts_by_source = {"pc": Counter(), "phone": Counter(), "remote": Counter()}
        self.last_request = None
        self.cache_size = cache_size
        self.clock = clock
        self.cache = OrderedDict()
        self.reload_result = None
        self.managed_metadata = managed_metadata

    def enabled(self):
        setting = read_json(self.state / "control.json", {"mode": "off"})
        return setting.get("mode") == "on" or (
            setting.get("mode") == "pause" and time.time() >= setting.get("until", float("inf")))

    def count(self, key, source=None):
        with self.lock:
            self.counts[key] += 1
            if source in self.counts_by_source:
                self.counts_by_source[source][key] += 1
            self.last_request = time.time()

    def snapshot(self):
        with self.lock:
            return {"filter_enabled": self.enabled(), "counts": dict(self.counts),
                    "counts_by_source": {source: dict(counts)
                                         for source, counts in self.counts_by_source.items()},
                    "last_request_unix": self.last_request,
                    "cache_entries": len(self.cache), "cache_capacity": self.cache_size,
                    "block_rules": len(self.block), "allow_rules": len(self.allow),
                    "last_reload": self.reload_result, "managed_list": self.managed_metadata}

    def reload_rules(self, blocklist, allowlist, request_id, managed=False, record=True):
        # Parse both lists before replacing either. A failed reload keeps the old rules.
        try:
            block, allow, metadata = load_rule_sets(blocklist, allowlist, self.state, managed)
        except (ValueError, OSError, dns.exception.DNSException) as exc:
            if record:
                with self.lock:
                    self.reload_result = {"id": request_id, "ok": False, "error": str(exc)}
            return False
        with self.lock:
            self.block, self.allow = block, allow
            self.managed_metadata = metadata
            self.cache.clear()
            if record:
                self.reload_result = {"id": request_id, "ok": True}
        return True

    def cached(self, key):
        with self.lock:
            item = self.cache.get(key)
            if item is None:
                return None
            born, deadline, wire = item
            now = self.clock()
            if now >= deadline:
                del self.cache[key]
                return None
            self.cache.move_to_end(key)
        reply = dns.message.from_wire(wire)
        # Round elapsed time up: never extend the original upstream TTL.
        age = math.ceil(now - born)
        for section in (reply.answer, reply.authority, reply.additional):
            for rrset in section:
                rrset.ttl = max(0, rrset.ttl - age)
        return reply

    def remember(self, key, reply):
        # Only complete positive address replies, never cache NXDOMAIN, errors,
        # truncated answers, DNSSEC requests, or answers with a zero TTL.
        if (not self.cache_size or reply.rcode() != dns.rcode.NOERROR
                or reply.flags & dns.flags.TC or not reply.answer):
            return
        if not any(rr.rdtype == key[1] for rr in reply.answer):
            return
        ttls = [rr.ttl for section in (reply.answer, reply.authority, reply.additional)
                for rr in section]
        ttl = min([300, *ttls])
        if ttl <= 0:
            return
        try:
            wire = reply.to_wire(max_size=65535)
        except dns.exception.DNSException:
            return
        now = self.clock()
        with self.lock:
            self.cache[key] = (now, now + ttl, wire)
            self.cache.move_to_end(key)
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)

    def answer(self, wire, tcp=False, source=None):
        try:
            query = dns.message.from_wire(wire)
        except Exception:
            self.count("invalid", source)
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
            self.count("invalid", source)
            return finish(response)
        question = query.question[0]
        name = question.name.to_text(omit_final_dot=True)
        with self.lock:
            blocked = not suffix_match(name, self.allow) and suffix_match(name, self.block)
        if self.enabled() and blocked:
            # NXDOMAIN blocks every record type, including HTTPS/SVCB.
            # No synthetic address, redirect, or long negative TTL.
            response.set_rcode(dns.rcode.NXDOMAIN)
            self.count("blocked", source)
            return finish(response)
        try:
            # Rebuild query to avoid forwarding client IP metadata (e.g. ECS).
            clean = dns.message.make_query(question.name, question.rdtype,
                                           question.rdclass, use_edns=0,
                                           want_dnssec=bool(query.ednsflags & dns.flags.DO))
            clean.flags |= query.flags & dns.flags.CD
            cacheable = (self.cache_size and question.rdtype in (dns.rdatatype.A, dns.rdatatype.AAAA)
                         and not query.ednsflags & dns.flags.DO and not query.flags & dns.flags.CD)
            key = (question.name.canonicalize(), question.rdtype, question.rdclass)
            reply = self.cached(key) if cacheable else None
            if reply is None:
                reply = self.forward(clean)
                if not clean.is_response(reply):
                    raise ValueError("Unexpected upstream response")
                if cacheable:
                    self.remember(key, reply)
                self.count("forwarded", source)
            else:
                self.count("cache_hits", source)
            reply.id = query.id
            reply.question = query.question
            if query.edns < 0:
                if reply.rcode() > 15:
                    reply.set_rcode(dns.rcode.SERVFAIL)
                reply.use_edns(edns=-1)
            return finish(reply)
        except Exception:
            response.set_rcode(dns.rcode.SERVFAIL)
            self.count("upstream_errors", source)
            return finish(response)


class RestrictedServer(socketserver.ThreadingMixIn):
    daemon_threads = True
    allow_reuse_address = False

    def configure(self, engine, clients, auto=False):
        self.engine = engine
        self.clients = frozenset(clients)
        self.auto = auto
        self.capacity = threading.BoundedSemaphore(32)

    def verify_request(self, request, address):
        return address[0] in self.clients

    def source_group(self, address):
        return "pc" if address[0] == self.server_address[0] else ("phone" if self.auto else "remote")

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
        self.engine.count("transport_errors", self.source_group(address))


class UDPServer(RestrictedServer, socketserver.UDPServer):
    pass


class TCPServer(RestrictedServer, socketserver.TCPServer):
    pass


class UDPHandler(socketserver.BaseRequestHandler):
    def handle(self):
        if not self.server.verify_request(self.request, self.client_address):
            return
        wire, sock = self.request
        result = self.server.engine.answer(wire, source=self.server.source_group(self.client_address))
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
            if not self.server.verify_request(self.request, self.client_address):
                return
            prefix = read_exact(self.request, 2)
            if prefix is None:
                return
            length = struct.unpack("!H", prefix)[0]
            if length < 12:
                return
            wire = read_exact(self.request, length)
            if wire is None:
                return
            if not self.server.verify_request(self.request, self.client_address):
                return
            reply = self.server.engine.answer(wire, tcp=True,
                                              source=self.server.source_group(self.client_address))
            if reply is None:
                return
            self.request.sendall(struct.pack("!H", len(reply)) + reply)


def prepare_serve_args(args):
    if args.auto:
        if args.bind is not None or args.client:
            raise ValueError("--auto cannot be combined with --bind or --client")
        if args.port is not None and not 1 <= args.port <= 65535:
            raise ValueError("Invalid DNS port")
        print("Discovering your existing trusted " +
              ("Tailscale iOS devices..." if args.tailnet else "Wi-Fi iPhone pairing..."),
              flush=True)
        key = getattr(args, "device_key", None)
        expected_bind = getattr(args, "expect_bind", None)
        if expected_bind and not key:
            raise ValueError("--expect-bind requires --device-key")
        candidate = (discover(tailnet=args.tailnet, expected=key, expected_bind=expected_bind)
                     if key else discover(tailnet=args.tailnet))
        args.selected_identity = candidate.identity
        args.bind = candidate.pc_ip
        args.client = [candidate.phone_ip, candidate.pc_ip]
        args.port = 53 if args.port is None else args.port
        print(f"Selected {candidate.name}; PC DNS address: {args.bind}")
        if args.port != 53:
            print("Nonstandard test port: do not configure the iPhone to use this DNS listener.")
    else:
        if getattr(args, "reconnect", False) or getattr(args, "device_key", None) or getattr(args, "expect_bind", None):
            raise ValueError("Device selection and reconnection require --auto")
        args.bind = args.bind or "127.0.0.1"
        args.port = DEFAULT_PORT if args.port is None else args.port
    return args


def prepare_check_args(args):
    if args.auto:
        if args.server is not None or args.port is not None or args.tailnet:
            raise ValueError("--auto uses the live listener status; omit --server, --port, and --tailnet")
        data = read_json(args.state_dir / "status.json", {})
        if (not data.get("running") or time.time() - data.get("updated_unix", 0) > 5
                or data.get("transport") not in ("local", "tailnet")
                or not data.get("bind") or not isinstance(data.get("port"), int)
                or not 1 <= data["port"] <= 65535):
            raise ValueError("No fresh DNS listener status; start serve and wait for it to listen.")
        args.server = data["bind"]
        args.port = data["port"]
        args.tailnet = data["transport"] == "tailnet"
    else:
        args.server = args.server or "127.0.0.1"
        args.port = DEFAULT_PORT if args.port is None else args.port
    return args


def request_rule_reload(state):
    status = read_json(state / "status.json", {})
    if not status.get("running") or time.time() - status.get("updated_unix", 0) > 5:
        raise ValueError("DNS service is not running in this state directory")
    request_id = uuid.uuid4().hex
    atomic_json(state / "reload.json", {"id": request_id})
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        status = read_json(state / "status.json", {})
        result = status.get("last_reload") or {}
        if result.get("id") == request_id:
            if not result.get("ok"):
                raise ValueError("Reload rejected; previous rules kept: " + result.get("error", "unknown error"))
            print(f"Rules reloaded: {status['block_rules']} blocked, {status['allow_rules']} allowed.")
            return
        time.sleep(0.2)
    raise ValueError("No reload acknowledgement yet; inspect status before retrying")


def managed_refresh_worker(state, hours, stop, results):
    """Keep HTTP fetches off the DNS and status threads; only publish complete lists."""
    interval = hours * 3600
    try:
        age = max(0, time.time() - (state / managed_list.FILE_NAME).stat().st_mtime)
    except OSError:
        age = interval
    delay = max(0, interval - age)
    while not stop.wait(delay):
        try:
            metadata = managed_list.refresh(state)
            result = {"ok": True, **metadata, "updated_unix": time.time()}
            delay = interval
        except (OSError, ValueError) as exc:
            result = {"ok": False, "error": str(exc), "updated_unix": time.time()}
            delay = min(interval, 3600)  # retry later, never spin
        if not stop.is_set():
            results.put(result)


def reconnect_worker(identity, bind, tailnet, interval, stop, results):
    """Rediscover only the selected previously authenticated identity."""
    while not stop.wait(interval):
        try:
            candidate = match_device(discover_candidates(tailnet), identity)
            if candidate.pc_ip != bind:
                result = {"state": "pc_address_changed", "new_bind": candidate.pc_ip}
            else:
                result = {"state": "verified", "phone": candidate.phone_ip}
        except Exception:
            result = {"state": "discovery_unavailable"}
        if not stop.is_set():
            results.put(result)


def apply_reconnection(result, bind, clients, servers, tailnet):
    """Replace, never extend, the previous permitted phone address."""
    if result.get("state") != "verified":
        return clients
    phone = local_ip(result["phone"], tailnet)
    if phone == bind:
        raise ValueError("Discovered phone address equals PC listener.")
    updated = [phone, bind]
    for server in servers:
        server.clients = frozenset(updated)
    return updated


def request_shutdown(state):
    status = read_json(state / "status.json", {})
    if not live_status(status) or not status.get("instance_id"):
        raise ValueError("No compatible live listener; stop the original terminal manually if needed.")
    atomic_json(state / "stop.json", {"instance_id": status["instance_id"]})


def serve(args):
    # A second process must not overwrite controls/heartbeat for the first.
    with exclusive_lock(args.state_dir / "listener.lock"):
        if live_status(read_json(args.state_dir / "status.json", {})):
            raise ValueError("A listener is already running in this state directory.")
        return _serve(args)


def _serve(args):
    args = prepare_serve_args(args)
    bind = local_ip(args.bind, args.tailnet)
    clients = [local_ip(s, args.tailnet) for s in args.client]
    if not clients and not ipaddress.ip_address(bind).is_loopback:
        raise ValueError("--client PHONE_IP is required for LAN access")
    if not 1 <= args.port <= 65535:
        raise ValueError("Invalid DNS port")
    if not 0 <= args.cache_size <= 8192:
        raise ValueError("Cache size must be between 0 and 8192")
    if args.tailnet:
        verify_tailnet_bind(bind)
    clients = clients or [bind]
    if args.reconnect and not getattr(args, "selected_identity", None):
        raise ValueError("Automatic reconnection requires a stable verified device identity.")
    if args.refresh_hours is not None and not args.managed_list:
        raise ValueError("--refresh-hours requires --managed-list")
    hours = (24 if args.managed_list else 0) if args.refresh_hours is None else args.refresh_hours
    if not 0 <= hours <= 168:
        raise ValueError("Refresh interval must be 0 (disabled) to 168 hours")
    block, allow, metadata = load_rule_sets(args.blocklist, args.allowlist,
                                           args.state_dir, args.managed_list)
    def upstream(query):
        # TLS certificate verification is on. No system DNS bootstrap required.
        # Explicit upstream: the PC sends unblocked domains to Cloudflare.
        return dns.query.https(query, "https://cloudflare-dns.com/dns-query",
                               bootstrap_address="1.1.1.1", timeout=4)
    engine = Filter(block, allow, args.state_dir, upstream, cache_size=args.cache_size,
                    managed_metadata=metadata)
    # Both sockets must be available before publishing service state.
    with UDPServer((bind, args.port), UDPHandler) as udp, TCPServer((bind, args.port), TCPHandler) as tcp:
        instance_id = uuid.uuid4().hex
        for server in (udp, tcp):
            server.configure(engine, clients, auto=args.auto)
        atomic_json(args.state_dir / "control.json",
                    {"mode": "off" if args.start_off else "on"})
        # Ignore stale reload requests from a previous run; initial lists are already read.
        reload_id = read_json(args.state_dir / "reload.json", {}).get("id")
        workers = [threading.Thread(target=s.serve_forever, daemon=True) for s in (udp, tcp)]
        for worker in workers:
            worker.start()
        print(f"DNS filter listening on {bind}:{args.port}; allowed: {', '.join(clients)}", flush=True)
        if metadata:
            print(f"Managed Light list: {metadata['entries']:,} domains; "
                  f"refresh {'every ' + str(hours) + 'h' if hours else 'disabled'}.", flush=True)
        print("Keep this running while your phone uses it. Restore the previous DNS before stopping.",
              flush=True)
        stop_refresh = threading.Event()
        refresh_results = queue.Queue()
        reconnect_results = queue.Queue()
        connection = {"state": "monitoring" if args.reconnect else "not_monitored"}
        last_refresh = None
        if hours:
            threading.Thread(target=managed_refresh_worker,
                             args=(args.state_dir, hours, stop_refresh, refresh_results),
                             daemon=True).start()
        if args.reconnect:
            threading.Thread(target=reconnect_worker,
                             args=(args.selected_identity, bind, args.tailnet, 120,
                                   stop_refresh, reconnect_results), daemon=True).start()
        try:
            status_error = False
            while True:
                if read_json(args.state_dir / "stop.json", {}).get("instance_id") == instance_id:
                    break
                try:
                    result = reconnect_results.get_nowait()
                except queue.Empty:
                    pass
                else:
                    try:
                        clients = apply_reconnection(result, bind, clients, (udp, tcp), args.tailnet)
                        connection = result
                    except ValueError:
                        connection = {"state": "discovery_unavailable"}
                requested = read_json(args.state_dir / "reload.json", {}).get("id")
                if requested and requested != reload_id:
                    reload_id = requested
                    result = engine.reload_rules(args.blocklist, args.allowlist, reload_id,
                                                 managed=args.managed_list)
                    print("Rules reloaded." if result else "Rule reload failed; previous rules kept.", flush=True)
                try:
                    last_refresh = refresh_results.get_nowait()
                except queue.Empty:
                    pass
                else:
                    if last_refresh["ok"]:
                        last_refresh["applied"] = engine.reload_rules(
                            args.blocklist, args.allowlist, None, managed=True, record=False)
                    print("Managed list refreshed." if last_refresh.get("applied") else
                          "Managed list refresh not applied; previous active rules kept.", flush=True)
                try:
                    atomic_json(args.state_dir / "status.json",
                                {**engine.snapshot(), "running": True, "updated_unix": time.time(),
                                 "instance_id": instance_id, "connection": connection,
                                 "bind": bind, "port": args.port, "clients": clients,
                                 "refresh_hours": hours, "last_managed_refresh": last_refresh,
                                 "transport": "tailnet" if args.tailnet else "local"})
                    status_error = False
                except OSError as exc:
                    if not status_error:
                        print(f"Status file unavailable (DNS continues): {exc}", flush=True)
                    status_error = True
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            stop_refresh.set()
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
    run.add_argument("--auto", action="store_true", help="Discover an already trusted phone; use port 53 by default")
    run.add_argument("--reconnect", action="store_true",
                     help="Periodically reverify the same phone and update its allowed IP")
    run.add_argument("--device-key", help=argparse.SUPPRESS)
    run.add_argument("--expect-bind", help=argparse.SUPPRESS)
    run.add_argument("--bind", help="Manual local bind (default: 127.0.0.1)")
    run.add_argument("--port", type=int, help="DNS port (default: 10553; auto: 53)")
    run.add_argument("--client", action="append", default=[])
    run.add_argument("--tailnet", action="store_true", help="Opt in to a verified Tailscale IPv4 listener")
    run.add_argument("--blocklist", type=Path)
    run.add_argument("--allowlist", type=Path)
    run.add_argument("--managed-list", action="store_true",
                     help="Use the locally downloaded HaGeZi Multi LIGHT list")
    run.add_argument("--refresh-hours", type=int,
                     help="Automatically refresh managed list (default 24h; 0 disables)")
    run.add_argument("--cache-size", type=int, default=2048, help="In-memory address cache entries; 0 disables")
    run.add_argument("--start-off", action="store_true")
    sub.add_parser("on")
    sub.add_parser("off")
    pause = sub.add_parser("pause")
    pause.add_argument("--seconds", type=int, default=120)
    sub.add_parser("status")
    sub.add_parser("reload", help="Reload the configured rule files without stopping DNS")
    sub.add_parser("update-list", help="Download and validate HaGeZi LIGHT; reload a running managed listener")
    stop = sub.add_parser("stop", help="Stop the listener only after restoring dependent devices' DNS")
    stop.add_argument("--dns-restored", action="store_true", required=True)
    check = sub.add_parser("check", help="Check ordinary and filtered DNS over UDP and TCP")
    check.add_argument("--auto", action="store_true", help="Check the current listener without entering its address")
    check.add_argument("--server", help="Manual DNS address (default: 127.0.0.1)")
    check.add_argument("--port", type=int, help="Manual DNS port (default: 10553)")
    check.add_argument("--tailnet", action="store_true")
    check.add_argument("--blocked-domain", default="doubleclick.net")
    check.add_argument("--connectivity-only", action="store_true",
                       help="Check only normal DNS, for example while filtering is paused")
    args = parser.parse_args()
    try:
        if args.command == "serve":
            serve(args)
        elif args.command == "check":
            args = prepare_check_args(args)
            server = local_ip(args.server, args.tailnet)
            success = True
            cases = [("example.com", dns.rcode.NOERROR)]
            if not args.connectivity_only:
                cases.append((args.blocked_domain, dns.rcode.NXDOMAIN))
            for method in (dns.query.udp, dns.query.tcp):
                for name, expected in cases:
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
        elif args.command == "reload":
            request_rule_reload(args.state_dir)
        elif args.command == "stop":
            request_shutdown(args.state_dir)
            print("Listener shutdown requested.")
        elif args.command == "update-list":
            print("Downloading HaGeZi Multi LIGHT over HTTPS...", flush=True)
            metadata = managed_list.refresh(args.state_dir)
            print(f"Validated {metadata['entries']:,} domains (version {metadata['version']}).")
            status = read_json(args.state_dir / "status.json", {})
            if (status.get("managed_list") and status.get("running")
                    and time.time() - status.get("updated_unix", 0) <= 5):
                request_rule_reload(args.state_dir)
            else:
                print("List saved locally. Start serve with --managed-list to activate it.")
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
