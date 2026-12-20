"""Discover only previously paired phones or the user's own tailnet peers.

Never installs software, creates pairing records, changes network settings,
scans IP ranges, or grants access to an entire subnet.
"""
import asyncio
from dataclasses import dataclass, field
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess

RFC1918 = tuple(ipaddress.ip_network(n) for n in
                ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16"))
TAILNET_RANGE = ipaddress.ip_network("100.64.0.0/10")


@dataclass(frozen=True)
class Candidate:
    name: str
    pc_ip: str
    phone_ip: str
    identity: str | None = field(default=None, compare=False, repr=False)


def device_key(kind, identifier):
    """Local pseudonymous stable identifier; never store trust records or raw UDIDs."""
    if not isinstance(identifier, str) or not identifier:
        return None
    return hashlib.sha256(f"{kind}:{identifier}".encode()).hexdigest()


def private_address(value, networks=RFC1918):
    try:
        address = ipaddress.IPv4Address(value)
    except (TypeError, ValueError):
        return None
    return str(address) if any(address in net for net in networks) else None


def on_link_source(phone_ip, route_lookup, interfaces):
    """Choose the OS-selected local source only if both endpoints are on-link."""
    phone = private_address(phone_ip)
    if not phone:
        return None
    try:
        source = private_address(route_lookup(phone))
    except OSError:
        return None
    if not source or source == phone:
        return None
    for address, prefix in interfaces:
        try:
            interface = ipaddress.IPv4Interface(f"{address}/{prefix}")
        except ValueError:
            continue
        if (str(interface.ip) == source and ipaddress.IPv4Address(phone) in interface.network
                and interface.network.prefixlen >= 8
                and ipaddress.IPv4Address(phone) not in (interface.network.network_address,
                                                         interface.network.broadcast_address)):
            return source
    return None


def route_source(phone_ip):
    # UDP connect selects a local route; no application datagram is sent.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.connect((phone_ip, 53))
        return sock.getsockname()[0]


def lan_source(phone_ip):
    import ifaddr  # dependency of the existing pymobiledevice3 installation
    interfaces = [(ip.ip, ip.network_prefix) for adapter in ifaddr.get_adapters()
                  for ip in adapter.ips if isinstance(ip.ip, str)]
    return on_link_source(phone_ip, route_source, interfaces)


def _iphone_info(lockdown):
    info = lockdown.short_info
    if (not lockdown.paired or not isinstance(info, dict)
            or not (info.get("DeviceClass") == "iPhone"
                    or str(info.get("ProductType", "")).startswith("iPhone"))):
        return None
    return (str(info.get("DeviceName") or "Paired iPhone"),
            info.get("UniqueDeviceID") or lockdown.udid)


def _candidate(name, address, source_lookup, identity=None):
    phone = private_address(address)
    pc = source_lookup(phone) if phone else None
    pc = private_address(pc) if pc else None
    return Candidate(name, pc, phone, identity) if pc and phone and pc != phone else None


async def discover_mobdev2(get_lockdowns, browse, create_lockdown, source_lookup):
    """Authenticate via existing lockdown records; recover IPv4 if IPv6 was first."""
    found = []
    ipv6_only = []
    async for address, lockdown in get_lockdowns(only_paired=True, timeout=4):
        try:
            info = _iphone_info(lockdown)
            if not info:
                continue
            name, identifier = info
            candidate = _candidate(name, address, source_lookup, device_key("lockdown", identifier))
            if candidate:
                found.append(candidate)
            elif identifier and ":" in address:
                ipv6_only.append((name, identifier, address.split("%", 1)[0]))
        finally:
            await lockdown.close()
    if ipv6_only:
        # The public enumeration API returns only the first reachable IP per
        # device. Match its advertised IPv6 to the service's IPv4 addresses,
        # then authenticate that IPv4 against the exact same known device.
        services = await browse(timeout=4)
        for name, identifier, ipv6 in ipv6_only:
            addresses = {a.ip for service in services
                         if any(a.ip.split("%", 1)[0] == ipv6 for a in service.addresses)
                         for a in service.addresses if private_address(a.ip)}
            for address in sorted(addresses)[:8]:
                candidate = _candidate(name, address, source_lookup, device_key("lockdown", identifier))
                if not candidate:
                    continue
                try:
                    client = await asyncio.wait_for(
                        create_lockdown(hostname=address, udid=identifier), timeout=5)
                except Exception:
                    continue
                try:
                    verified = _iphone_info(client)
                    if verified and verified[1] == identifier:
                        found.append(candidate)
                        break
                finally:
                    await client.close()
    return found


async def discover_remote(get_services, source_lookup):
    """RemotePairing verifies a stored record without starting a tunnel."""
    services = await get_services(bonjour_timeout=4, first_address_only=False)
    found = []
    try:
        for service in services:
            if not str(service.remote_device_model).startswith("iPhone"):
                continue
            info = (service.handshake_info or {}).get("peerDeviceInfo", {})
            name = str(info.get("name") or info.get("deviceName") or "Remote-paired iPhone")
            candidate = _candidate(name, service.hostname, source_lookup,
                                   device_key("remote", getattr(service, "remote_identifier", None)))
            if candidate:
                found.append(candidate)
    finally:
        for service in services:
            try:
                await service.close()
            except Exception:
                pass
    return found


async def lan_candidates():
    try:
        from pymobiledevice3.bonjour import browse_mobdev2
        from pymobiledevice3.lockdown import get_mobdev2_lockdowns, create_using_mobdev2
    except ImportError as exc:
        raise ValueError("LAN auto-discovery needs your existing pymobiledevice3 installation "
                         "with paired Wi-Fi discovery support (11.71.0 or compatible).") from exc
    errors = []
    try:
        result = await asyncio.wait_for(discover_mobdev2(
            get_mobdev2_lockdowns, browse_mobdev2, create_using_mobdev2, lan_source), timeout=20)
        if result:
            return result
    except Exception as exc:
        errors.append(type(exc).__name__)
    try:
        from pymobiledevice3.remote.tunnel_service import get_remote_pairing_tunnel_services
        result = await asyncio.wait_for(discover_remote(get_remote_pairing_tunnel_services,
                                                       lan_source), timeout=20)
        if result:
            return result
    except Exception as exc:
        errors.append(type(exc).__name__)
    details = f" Discovery errors: {', '.join(errors)}." if errors else ""
    raise ValueError("No previously paired iPhone with a reachable private IPv4 was discovered. "
                     "Keep the phone awake, on the same Wi-Fi/LAN, and enable its trusted Wi-Fi "
                     "connection if already paired. No network access was opened. "
                     "An IPv6-only or isolated network is not supported by this DNS listener." + details)


def tailscale_executable():
    path = shutil.which("tailscale")
    if path:
        return path
    if os.name == "nt":
        candidate = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tailscale" / "tailscale.exe"
        if candidate.is_file():
            return str(candidate)
    return "tailscale"


def tailnet_candidates_from_status(status):
    """Only online iOS peers with the same authenticated owner, never shared peers."""
    if not isinstance(status, dict) or status.get("BackendState") != "Running":
        raise ValueError("Tailscale is not connected on the PC.")
    own = status.get("Self") or {}
    if not isinstance(own, dict) or not isinstance(status.get("Peer") or {}, dict):
        raise ValueError("Tailscale status did not contain valid device records.")
    owner = own.get("UserID")
    local = [ip for v in own.get("TailscaleIPs") or []
             if (ip := private_address(v, (TAILNET_RANGE,)))]
    if not isinstance(owner, int) or owner <= 0 or len(set(local)) != 1:
        raise ValueError("Could not identify the PC's owned Tailscale IPv4 address.")
    found = []
    for peer in (status.get("Peer") or {}).values():
        if (not isinstance(peer, dict) or peer.get("UserID") != owner
                or peer.get("AltSharerUserID") or peer.get("Tags")
                or peer.get("Online") is not True or str(peer.get("OS", "")).lower() != "ios"):
            continue
        for value in peer.get("TailscaleIPs") or []:
            phone = private_address(value, (TAILNET_RANGE,))
            if phone and phone != local[0]:
                found.append(Candidate(str(peer.get("HostName") or peer.get("DNSName") or "iOS device"),
                                       local[0], phone, device_key("tailnet", peer.get("ID"))))
    if not found:
        raise ValueError("No online iOS device belonging to your Tailscale login was found.")
    return found


def tailnet_candidates():
    try:
        result = subprocess.run([tailscale_executable(), "status", "--json"],
                                capture_output=True, text=True, timeout=8, check=True)
        status = json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise ValueError("Cannot read Tailscale status. Install/connect it on both devices first.") from exc
    return tailnet_candidates_from_status(status)


def choose_candidate(candidates, input_fn=input, output=print):
    # Never rely on an advertised name as identity; discovery has already
    # verified pairing/ownership. Deduplicate identical source/destination IPs.
    unique = {(c.pc_ip, c.phone_ip): c for c in candidates}
    choices = sorted(unique.values(), key=lambda c: (c.name.casefold(), c.phone_ip, c.pc_ip))
    if not choices:
        raise ValueError("No eligible phone discovered.")
    if len(choices) == 1:
        return choices[0]
    output("Choose your phone (nothing is opened until selection):")
    for index, candidate in enumerate(choices, 1):
        # Addresses are printed only locally when disambiguating, never transmitted.
        output(f"  {index}. {candidate.name} ({candidate.phone_ip})")
    try:
        choice = int(input_fn("Device number (0 cancels): "))
    except (ValueError, EOFError) as exc:
        raise ValueError("No device selected; no listener started.") from exc
    if not 1 <= choice <= len(choices):
        raise ValueError("No device selected; no listener started.")
    return choices[choice - 1]


def discover_candidates(tailnet=False):
    return tailnet_candidates() if tailnet else asyncio.run(lan_candidates())


def match_device(candidates, identity, expected_bind=None):
    if not identity:
        raise ValueError("No verified device identity was saved.")
    found = [c for c in candidates if c.identity == identity]
    if expected_bind is not None:
        found = [c for c in found if c.pc_ip == expected_bind]
    unique = {(c.pc_ip, c.phone_ip): c for c in found}
    if len(unique) != 1:
        raise ValueError("Saved phone/address not uniquely reachable; rediscover manually.")
    return next(iter(unique.values()))


def discover(tailnet=False, expected=None, expected_bind=None):
    candidates = discover_candidates(tailnet)
    if expected is not None:
        return match_device(candidates, expected, expected_bind)
    return choose_candidate(candidates)
