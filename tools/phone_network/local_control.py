"""Local lifecycle helpers, with no network or device configuration changes."""
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import time


@contextmanager
def exclusive_lock(path):
    """Hold a per-state-directory OS lock; crashes release it automatically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if handle.seek(0, os.SEEK_END) == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Another instance already owns this state directory.") from exc
        try:
            yield
        finally:
            # Closing the descriptor releases the lock on both platforms.
            pass


def live_status(data, now=None):
    try:
        age = (time.time() if now is None else now) - float(data.get("updated_unix", 0))
        return bool(data.get("running") and -2 <= age <= 5)
    except (TypeError, ValueError):
        return False


def startup_command(executable, script, state):
    exe = Path(executable)
    # Prefer the windowed interpreter on Windows; child resolver logs use files.
    windowed = exe.with_name("pythonw.exe")
    if windowed.is_file():
        exe = windowed
    cmd = subprocess.list2cmdline([str(exe), str(Path(script).resolve()),
                                   "--state-dir", str(Path(state).resolve()), "--startup"])
    if len(cmd) > 260:
        raise ValueError("Startup command is too long for Windows Run; move the project to a shorter path.")
    return cmd


STARTUP_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
STARTUP_NAME = "WordscaperPhoneNetwork"


def startup_enabled(expected):
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, STARTUP_KEY) as key:
            return winreg.QueryValueEx(key, STARTUP_NAME)[0] == expected
    except FileNotFoundError:
        return False


def set_startup(command, enabled):
    """Invoked only after the local user explicitly requests a startup change."""
    import winreg
    if enabled:
        with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, STARTUP_KEY, 0, winreg.KEY_SET_VALUE) as key:
            winreg.SetValueEx(key, STARTUP_NAME, 0, winreg.REG_SZ, command)
    else:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, STARTUP_KEY, 0,
                                winreg.KEY_SET_VALUE | winreg.KEY_QUERY_VALUE) as key:
                # Do not remove another checkout's entry.
                try:
                    if winreg.QueryValueEx(key, STARTUP_NAME)[0] == command:
                        winreg.DeleteValue(key, STARTUP_NAME)
                except FileNotFoundError:
                    pass
        except FileNotFoundError:
            pass
