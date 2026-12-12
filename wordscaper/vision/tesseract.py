from __future__ import annotations

import os
from pathlib import Path
import shutil


def resolve_tesseract_cmd(command: str | None = None, *, required: bool = True) -> str | None:
    """Resolve Tesseract from an explicit path, PATH, or common Windows installs."""
    explicit = command or os.environ.get("TESSERACT_CMD")
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)

    # PATH is preferred when the user has deliberately configured it.
    candidates.append("tesseract")

    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    program_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    local_app_data = os.environ.get("LOCALAPPDATA")
    candidates.extend((
        str(Path(program_files) / "Tesseract-OCR" / "tesseract.exe"),
        str(Path(program_files_x86) / "Tesseract-OCR" / "tesseract.exe"),
    ))
    if local_app_data:
        candidates.append(
            str(Path(local_app_data) / "Programs" / "Tesseract-OCR" / "tesseract.exe")
        )
        candidates.append(
            str(Path(local_app_data) / "Tesseract-OCR" / "tesseract.exe")
        )
    candidates.append(
        str(Path.home() / "scoop" / "apps" / "tesseract" / "current" / "tesseract.exe")
    )

    seen: set[str] = set()
    for candidate in candidates:
        expanded = os.path.expandvars(os.path.expanduser(candidate))
        if expanded in seen:
            continue
        seen.add(expanded)
        located = shutil.which(expanded)
        if located:
            return located
        path = Path(expanded)
        if path.is_file():
            return str(path)

    if not required:
        return None

    if explicit:
        raise RuntimeError(
            f"Tesseract was not found at '{explicit}'. Check the path to tesseract.exe."
        )
    raise RuntimeError(
        "Tesseract OCR was not found. Install it with "
        "'winget install --id UB-Mannheim.TesseractOCR -e', then reopen PowerShell. "
        "Wordscaper also checks the standard Windows install folders automatically. "
        "If Tesseract is installed elsewhere, pass --tesseract-cmd with its full path."
    )
