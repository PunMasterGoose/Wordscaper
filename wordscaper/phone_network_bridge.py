"""Compatibility entry point for the shared PhoneBotCore DNS preflight."""
# Keep subprocess available for existing integration tests and callers.
import subprocess

from phonebotcore.network import preflight

__all__ = ["preflight"]
