import sys
from pathlib import Path

from config import app_config

PROJECT = Path(__file__).resolve().parents[1]


def test_code_and_an_exe_inside_the_project_use_the_project_folder(monkeypatch):
    assert app_config._app_folder() == PROJECT
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(PROJECT / "dist" / "BetterBot.exe"))
    assert app_config._app_folder() == PROJECT


def test_an_exe_outside_the_project_uses_its_own_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "BetterBot.exe"))
    assert app_config._app_folder() == tmp_path.resolve()
