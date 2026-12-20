"""Testable dashboard operations; Windows UI and network discovery are separate."""
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from adblock import atomic_json, local_ip, read_json, request_shutdown
from auto_discovery import Candidate
from local_control import live_status
from managed_list import FILE_NAME

HERE = Path(__file__).resolve().parent


def listener_status(state):
    data = read_json(Path(state) / "status.json", {})
    data["running"] = live_status(data)
    return data


def saved_setup(candidate, tailnet, managed, reconnect):
    if not candidate.identity or not re.fullmatch(r"[0-9a-f]{64}", candidate.identity):
        raise ValueError("This device lacks a stable verified identity; do not configure automatic startup.")
    bind = local_ip(candidate.pc_ip, tailnet)
    local_ip(candidate.phone_ip, tailnet)
    return {"key": candidate.identity, "bind": bind, "tailnet": bool(tailnet),
            "managed": bool(managed), "reconnect": bool(reconnect)}


def console_python():
    path = Path(sys.executable)
    if path.name.lower() == "pythonw.exe":
        normal = path.with_name("python.exe")
        if normal.is_file():
            return str(normal)
    return str(path)


def cli_command(state, *args):
    return [console_python(), str(HERE / "adblock.py"), "--state-dir", str(Path(state).resolve()), *args]


def launch_args(state, setup):
    key = setup.get("key")
    if not isinstance(key, str) or not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("No verified saved device. Choose Start and discover the phone first.")
    tailnet = setup.get("tailnet") is True
    bind = local_ip(setup.get("bind"), tailnet)
    args = ["serve", "--auto", "--device-key", key, "--expect-bind", bind]
    if tailnet:
        args.append("--tailnet")
    if setup.get("managed") is True:
        if not (Path(state) / FILE_NAME).is_file():
            raise ValueError("Download the managed list with Update list before starting.")
        args.append("--managed-list")
    if setup.get("reconnect") is True:
        args.append("--reconnect")
    return cli_command(state, *args)


def spawn_listener(state, setup):
    state = Path(state)
    if listener_status(state).get("running"):
        raise ValueError("A listener is already running. Dashboard is attached to it.")
    cmd = launch_args(state, setup)
    state.mkdir(parents=True, exist_ok=True)
    # Never tie listener lifetime to the dashboard. Output contains no query history.
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with (state / "listener-dashboard.log").open("wb") as logfile:
        return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=logfile, stderr=logfile,
                                cwd=HERE, creationflags=flags)


def run_cli(state, *args, timeout=90):
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    result = subprocess.run(cli_command(state, *args), stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, errors="replace",
                            timeout=timeout, cwd=HERE, creationflags=flags)
    output = "\n".join(x.strip() for x in (result.stdout, result.stderr) if x.strip())
    if result.returncode:
        raise ValueError(output or f"Command exited with code {result.returncode}.")
    return output


def set_mode(state, mode, seconds=120):
    if not listener_status(state).get("running"):
        raise ValueError("Start the DNS listener first.")
    if mode not in ("on", "off", "pause"):
        raise ValueError("Unknown filter mode.")
    setting = {"mode": mode}
    if mode == "pause":
        if not 1 <= seconds <= 86400:
            raise ValueError("Invalid pause duration.")
        setting["until"] = time.time() + seconds
    atomic_json(Path(state) / "control.json", setting)


def confirmed_stop(state, confirmed=False):
    if not confirmed:
        raise ValueError("Restore phone DNS before stopping the listener.")
    request_shutdown(Path(state))


def log_tail(state):
    try:
        with (Path(state) / "listener-dashboard.log").open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - 10000))
            return handle.read().decode("utf-8", "replace")
    except OSError:
        return "No dashboard-owned listener log yet."
