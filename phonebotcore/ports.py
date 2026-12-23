"""Shared loopback port selection for native mobile video transports."""
from __future__ import annotations

import socket


def select_loopback_port(requested: int = 0) -> int:
    """Select an OS-assigned port for 0, or check an explicitly requested port.

    The returned number is available at the time of the check. The caller
    must still handle a bind failure if another process wins the handoff;
    transports accepting an already-bound socket should use that instead.
    """
    if not 0 <= requested <= 65535:
        raise ValueError("A mirror port must be between 0 and 65535.")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("127.0.0.1", requested))
        except OSError as exc:
            if requested:
                raise OSError(
                    f"Cannot bind requested mirror port {requested}. "
                    "Close its owner or use --port 0 for automatic selection. "
                    f"Original error: {exc}"
                ) from exc
            raise
        return probe.getsockname()[1]
