"""Register exactly one user-selected Phone Network configuration for all bots."""
from pathlib import Path

from adblock import atomic_json, read_json
from dashboard_core import HERE, console_python, launch_args


def registration_path():
    return Path.home() / ".phone-network-bots.json"


def bot_start_enabled(state, path=None):
    cfg = read_json(path or registration_path(), {})
    return (cfg.get("schema") == 1 and cfg.get("enabled") is True
            and cfg.get("state_dir") == str(Path(state).resolve())
            and cfg.get("launcher") == str(HERE / "bot_start.py"))


def set_bot_start(state, enabled, setup=None, path=None):
    state = Path(state).resolve()
    path = path or registration_path()
    if enabled:
        if not isinstance(setup, dict):
            raise ValueError("Start and test a trusted listener in the dashboard first.")
        launch_args(state, setup)  # Validate the saved scope; do not discover or bind.
        atomic_json(path, {"schema": 1, "enabled": True, "state_dir": str(state),
                           "python": console_python(), "launcher": str(HERE / "bot_start.py")})
    elif bot_start_enabled(state, path):
        atomic_json(path, {"schema": 1, "enabled": False})
