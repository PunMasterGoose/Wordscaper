"""Apply only the native port fix to an older Wordscaper checkout.

Run this script from an updated Lab checkout and point --repo to the
older checkout. It never merges branches, stages files or touches data.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected exactly one occurrence of {old.splitlines()[0]!r}")
    return text.replace(old, new, 1)


def patch_cli(text):
    new = ('ios.add_argument("--port", dest="ios_port", type=int, default=0,\n'
           '                     help="native mirror port (0 = automatically assigned, default)")')
    if new in text:
        return text
    return replace_once(text, 'ios.add_argument("--port", dest="ios_port", type=int, default=8765)', new)


def patch_session(text):
    if ('from phonebotcore.ports import select_loopback_port' in text
            and 'http_port=port,' in text
            and 'port = select_loopback_port(args.ios_port)' in text
            and 'reader = VideoReader(port,' in text):
        return text
    text = replace_once(text, 'from PIL import Image\n',
                        'from PIL import Image\n\nfrom phonebotcore.ports import select_loopback_port\n')
    text = replace_once(text,
        '    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:\n'
        '        probe.bind(("127.0.0.1", args.ios_port))\n\n'
        '    reader = VideoReader(args.ios_port, args.ios_width, latest_only=True)\n',
        '    port = select_loopback_port(args.ios_port) if args.ios_port else None\n')
    text = replace_once(text, '        server = ScreenStreamServer(\n',
        '        # Allocate automatic ports just before the service starts, after USB setup.\n'
        '        if port is None:\n'
        '            port = select_loopback_port()\n'
        '        print(f"Native mirror port: {port}" + (" (automatic)" if args.ios_port == 0 else ""), flush=True)\n'
        '        reader = VideoReader(port, args.ios_width, latest_only=True)\n'
        '        server = ScreenStreamServer(\n')
    text = replace_once(text, 'http_port=args.ios_port,', 'http_port=port,')
    return text


def prepare(repo):
    changes = {}
    for relative, transform in (
        ("wordscaper/cli.py", patch_cli),
        ("wordscaper/device/native_ios.py", patch_session),
    ):
        path = repo / relative
        raw = path.read_bytes()
        text = raw.decode("utf-8")
        normalized = text.replace("\r\n", "\n")
        changed = transform(normalized)
        compile(changed, str(path), "exec")
        updated = changed.replace("\n", "\r\n") if b"\r\n" in raw else changed
        if updated.encode("utf-8") != raw:
            changes[path] = updated.encode("utf-8")
    helper = repo / "phonebotcore/ports.py"
    source = (ROOT / "phonebotcore/ports.py").read_bytes()
    if helper.exists():
        if helper.read_bytes().replace(b"\r\n", b"\n") != source.replace(b"\r\n", b"\n"):
            raise ValueError(f"Different helper already exists at {helper}; refusing to overwrite it.")
    else:
        changes[helper] = source
    init = helper.parent / "__init__.py"
    if not init.exists():
        changes[init] = b'"""Shared components for native phone bots."""\n'
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--check", action="store_true", help="verify source shapes without writing")
    args = parser.parse_args()
    repo = args.repo.resolve()
    try:
        pending = subprocess.run(
            ["git", "-C", str(repo), "ls-files", "-u"], check=True, capture_output=True, text=True
        )
        if pending.stdout.strip():
            raise ValueError("Resolve or abort the unfinished Git operation first.")
        for name in ("CHERRY_PICK_HEAD", "MERGE_HEAD", "REVERT_HEAD"):
            if subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "-q", name],
                              capture_output=True).returncode == 0:
                raise ValueError(f"Finish or abort {name} before applying the backport.")
        changes = prepare(repo)
    except (OSError, ValueError, SyntaxError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"No changes made. {exc}\n")
    if not changes:
        print("Native port fix already present.")
        return
    for path in changes:
        print(("Would update " if args.check else "Updating ") + str(path.relative_to(repo)))
    if args.check:
        return
    for path, content in changes.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    print("Native port fix applied. Existing startup and answer-bank files were preserved.")


if __name__ == "__main__":
    main()
