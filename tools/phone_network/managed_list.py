"""Opt-in, validated HaGeZi Multi LIGHT domain-only list.

Downloads are explicit or scheduled by an opted-in listener. No query history,
credentials, telemetry, executable content, or arbitrary URLs are involved.
"""
import ipaddress
from http.client import HTTPException
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

SOURCE = "https://raw.githubusercontent.com/hagezi/dns-blocklists/main/wildcard/light-onlydomains.txt"
FILE_NAME = "hagezi-light.txt"
MAX_BYTES = 8 * 1024 * 1024
MIN_ENTRIES = 10_000
MAX_ENTRIES = 500_000
LABEL = re.compile(r"[a-z0-9_-]{1,63}\Z", re.ASCII)
CANARIES = ("example.com", "example.org", "apple.com", "icloud.com",
            "github.com", "cloudflare-dns.com")


def parse_list(payload):
    """Validate the provider's format, including count and protected root names."""
    if len(payload) > MAX_BYTES:
        raise ValueError("Managed list is too large.")
    content = payload.decode("utf-8-sig")
    entries = set()
    title = version = declared = None
    for i, line in enumerate(content.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            key, _, value = line[1:].strip().partition(":")
            if key == "Title":
                title = value.strip()
            elif key == "Version":
                version = value.strip()
            elif key == "Number of entries":
                declared = int(value.strip())
            continue
        domain = line.lower()
        if (len(domain) > 253 or "." not in domain
                or not all(LABEL.fullmatch(label) for label in domain.split("."))
                or domain.split(".")[-1].isdigit()):
            raise ValueError(f"Invalid managed domain on line {i}.")
        try:
            ipaddress.ip_address(domain)
        except ValueError:
            pass
        else:
            raise ValueError(f"IP address instead of domain on line {i}.")
        if domain in entries:
            raise ValueError(f"Duplicate managed domain on line {i}.")
        entries.add(domain)
        if len(entries) > MAX_ENTRIES:
            raise ValueError("Managed list exceeds its entry limit.")
    if (not title or "Multi LIGHT" not in title or not version
            or not re.fullmatch(r"[0-9.]{1,40}", version)
            or not declared or not MIN_ENTRIES <= declared <= MAX_ENTRIES
            or declared != len(entries)):
        raise ValueError("Managed list is incomplete, unexpected, or has an invalid entry count.")
    for name in CANARIES:
        parts = name.split(".")
        if any(".".join(parts[i:]) in entries for i in range(len(parts)-1)):
            raise ValueError(f"Managed list contains protected connectivity domain {name}.")
    return frozenset(entries), {"source": SOURCE, "version": version, "entries": len(entries)}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise HTTPError(req.full_url, code, "Unexpected redirect from blocklist source", headers, fp)


def download():
    opener = build_opener(NoRedirect())  # system TLS verification remains enabled
    request = Request(SOURCE, headers={"User-Agent": "Wordscaper-Phone-Network/1.0",
                                        "Accept": "text/plain"})
    deadline = time.monotonic() + 60
    try:
        with opener.open(request, timeout=10) as response:
            if response.status != 200:
                raise ValueError("Unexpected managed-list HTTP response.")
            length = response.headers.get("Content-Length")
            if length and not 0 < int(length) <= MAX_BYTES:
                raise ValueError("Managed list has an invalid download size.")
            chunks = bytearray()
            while True:
                if time.monotonic() > deadline:
                    raise ValueError("Managed-list download exceeded time limit.")
                data = response.read(65536)
                if not data:
                    break
                chunks.extend(data)
                if len(chunks) > MAX_BYTES:
                    raise ValueError("Managed list exceeds download limit.")
            return bytes(chunks)
    except (HTTPError, URLError, HTTPException) as exc:
        raise ValueError("Unable to download the managed list over HTTPS; existing file retained.") from exc


def load(state):
    path = Path(state) / FILE_NAME
    if not path.is_file():
        raise ValueError("Managed list not downloaded. Run update-list first.")
    # Bound reads even if a local file is unexpectedly large.
    with path.open("rb") as handle:
        return parse_list(handle.read(MAX_BYTES + 1))


def refresh(state, downloader=download):
    """Only replace the existing list after complete validation."""
    payload = downloader()
    _, metadata = parse_list(payload)
    state = Path(state)
    state.mkdir(parents=True, exist_ok=True)
    path = state / FILE_NAME
    fd, tmp = tempfile.mkstemp(dir=state, prefix=FILE_NAME + ".")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05 * (attempt+1))
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return metadata
