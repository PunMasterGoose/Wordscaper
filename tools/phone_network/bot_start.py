"""Ensure the dashboard-selected shared DNS listener is ready before a bot starts."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
import time

from adblock import read_json
from dashboard_core import launch_args, listener_status, run_cli, spawn_listener
from local_control import exclusive_lock


@contextmanager
def serialized_start(state):
    deadline = time.monotonic() + 85
    while True:
        lock = exclusive_lock(state / "bot-start.lock")
        try:
            lock.__enter__()
        except ValueError:
            if time.monotonic() >= deadline:
                raise ValueError("Another bot is still checking DNS. Try again or inspect the dashboard.")
            time.sleep(.25)
        else:
            break
    try:
        yield
    finally:
        lock.__exit__(None, None, None)


def matching(status, setup):
    clients = status.get("clients") or []
    return (status.get("bind") == setup["bind"] and status.get("port") == 53
            and status.get("transport") == ("tailnet" if setup.get("tailnet") else "local")
            and len(clients) == 2 and setup["bind"] in clients
            and len(set(clients)) == 2
            and bool(status.get("managed_list")) == bool(setup.get("managed")))


def ensure_ready(state, wait_seconds=65, *, enable_filter=False):
    state = Path(state)
    with serialized_start(state):
        setup = read_json(state / "dashboard.json", {}).get("last_setup")
        if not isinstance(setup, dict):
            raise ValueError("No saved DNS setup. Start a trusted listener with the Phone Network dashboard first.")
        launch_args(state, setup)
        status = listener_status(state)
        if not status.get("running"):
            # The listener itself also holds an OS lock; never stop or replace another process.
            print("Phone Network: starting saved listener.", flush=True)
            try:
                child = spawn_listener(state, setup)
            except ValueError:
                if not listener_status(state).get("running"):
                    raise
                child = None
            deadline = time.monotonic() + wait_seconds
            while True:
                status = listener_status(state)
                if status.get("running"):
                    break
                if time.monotonic() >= deadline:
                    raise ValueError("DNS listener did not become ready. See View listener log in the dashboard.")
                if child is not None and child.poll() is not None:
                    # Dashboard may have won the startup race. Give its heartbeat a moment.
                    deadline = min(deadline, time.monotonic() + 5)
                    child = None
                time.sleep(.25)
        else:
            print("Phone Network: reusing existing listener.", flush=True)
        if not matching(status, setup):
            raise ValueError("Running listener does not match the saved configuration. Check the dashboard; no listener was stopped.")
        if enable_filter and not status.get("filter_enabled"):
            print("Phone Network: enabling filtering for AutoLaunch.", flush=True)
            print(run_cli(state, "on", timeout=20), flush=True)
            deadline = time.monotonic() + 6
            while True:
                status = listener_status(state)
                if not status.get("running") or not matching(status, setup):
                    raise ValueError("Listener changed while enabling filtering; aborting AutoLaunch.")
                if status.get("filter_enabled") is True:
                    break
                if time.monotonic() >= deadline:
                    raise ValueError("Filtering did not become active. Inspect Phone Network.")
                time.sleep(.25)
        args = ["check", "--auto"]
        if not status.get("filter_enabled") or status.get("allow_rules"):
            args.append("--connectivity-only")
        print(run_cli(state, *args, timeout=20), flush=True)
        if enable_filter:
            status = listener_status(state)
            if (not status.get("running") or not matching(status, setup)
                    or status.get("filter_enabled") is not True):
                raise ValueError("Filtering changed during DNS verification; aborting AutoLaunch.")
            print("Phone Network: filtering enabled and PC DNS checks passed.", flush=True)
        else:
            print("Phone Network: PC DNS checks passed.", flush=True)
        if not status.get("filter_enabled"):
            print("Phone Network: filtering is paused/off; left unchanged.", flush=True)
        elif status.get("allow_rules"):
            print("Phone Network: custom allow rules active; connectivity check only.", flush=True)
        if not any((status.get("counts_by_source") or {}).get("phone", {}).values()):
            print("Phone Network: no phone DNS requests seen yet. Verify the phone uses this DNS; PC tests alone do not prove that.", flush=True)
        else:
            print("Phone Network: phone DNS traffic has been observed during this listener session.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--enable-filter", action="store_true",
                        help="explicit AutoLaunch request to enable and verify DNS filtering")
    args = parser.parse_args()
    try:
        ensure_ready(args.state_dir, enable_filter=args.enable_filter)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Phone Network: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
