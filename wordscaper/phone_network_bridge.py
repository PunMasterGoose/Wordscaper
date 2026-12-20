"""Optional, per-user Phone Network preflight shared by the puzzle projects."""
import json
from pathlib import Path
import subprocess
import sys


def preflight(skip=False, registration=None):
    if skip:
        return True
    path = Path(registration) if registration is not None else Path.home() / ".phone-network-bots.json"
    try:
        try:
            cfg = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return True
        if not isinstance(cfg, dict) or cfg.get("schema") != 1 or type(cfg.get("enabled")) is not bool:
            raise ValueError("Invalid bot integration setting.")
        if not cfg["enabled"]:
            return True
        python, launcher, state = (Path(cfg[key]) for key in ("python", "launcher", "state_dir"))
        if not all(p.is_absolute() for p in (python, launcher, state)):
            raise ValueError("Invalid Phone Network paths.")
        if (not python.is_file() or launcher.name != "bot_start.py" or not launcher.is_file()
                or not launcher.with_name("adblock.py").is_file()):
            raise ValueError("Phone Network was moved or is unavailable. Re-enable integration in its dashboard.")
        print("Phone Network: checking shared DNS listener…", flush=True)
        result = subprocess.run([str(python), str(launcher), "--state-dir", str(state)],
                                stdin=subprocess.DEVNULL, timeout=180, check=False)
        if result.returncode == 0:
            return True
        raise ValueError("Shared DNS check failed.")
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        print(f"Phone Network: {exc}", file=sys.stderr)
        print("Bot startup stopped. Open Phone Network and inspect its listener. "
              "Use --no-phone-network only after verifying your phone's DNS works independently.",
              file=sys.stderr)
        return False
