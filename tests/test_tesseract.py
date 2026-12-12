from pathlib import Path

import pytest

from wordscaper.vision.tesseract import resolve_tesseract_cmd


def test_resolves_tesseract_from_path(monkeypatch):
    monkeypatch.delenv("TESSERACT_CMD", raising=False)
    monkeypatch.setattr("wordscaper.vision.tesseract.shutil.which",
                        lambda value: r"C:\Tools\tesseract.exe" if value == "tesseract" else None)
    assert resolve_tesseract_cmd() == r"C:\Tools\tesseract.exe"


def test_resolves_standard_program_files_install(monkeypatch, tmp_path):
    install = tmp_path / "Tesseract-OCR"
    install.mkdir()
    executable = install / "tesseract.exe"
    executable.write_text("test executable", encoding="utf-8")
    monkeypatch.setenv("ProgramFiles", str(tmp_path))
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path / "missing-x86"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "missing-local"))
    monkeypatch.setenv("TESSERACT_CMD", "")
    monkeypatch.setattr("wordscaper.vision.tesseract.shutil.which", lambda _: None)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "missing-home"))
    assert resolve_tesseract_cmd() == str(executable)


def test_explicit_missing_path_has_actionable_error(monkeypatch):
    monkeypatch.setattr("wordscaper.vision.tesseract.shutil.which", lambda _: None)
    with pytest.raises(RuntimeError, match="Check the path to tesseract.exe"):
        resolve_tesseract_cmd(r"C:\NotInstalled\tesseract.exe")


def test_optional_resolution_returns_none_when_not_installed(monkeypatch, tmp_path):
    monkeypatch.setenv("ProgramFiles", str(tmp_path / "missing-program-files"))
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path / "missing-x86"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "missing-local"))
    monkeypatch.delenv("TESSERACT_CMD", raising=False)
    monkeypatch.setattr("wordscaper.vision.tesseract.shutil.which", lambda _: None)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "missing-home"))
    assert resolve_tesseract_cmd(required=False) is None
