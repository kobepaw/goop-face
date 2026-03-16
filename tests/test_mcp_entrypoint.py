"""Tests for the public MCP entrypoint behavior."""

from __future__ import annotations

import types

import pytest

import goop_face.mcp as mcp_module


def test_main_prints_install_hint_when_mcp_extra_is_missing(monkeypatch, capsys):
    def fake_import_module(name: str):
        assert name == "goop_face.mcp.server"
        raise ModuleNotFoundError("No module named 'mcp'", name="mcp")

    monkeypatch.setattr(mcp_module.importlib, "import_module", fake_import_module)

    exit_code = mcp_module.main()

    captured = capsys.readouterr()
    assert exit_code == 1
    assert 'pip install "goop-face[mcp]"' in captured.err
    assert captured.out == ""


def test_main_runs_server_when_optional_dependency_is_available(monkeypatch):
    calls: list[str] = []

    def fake_main():
        calls.append("ran")

    fake_server_module = types.SimpleNamespace(main=fake_main, mcp_server=object())

    monkeypatch.setattr(
        mcp_module.importlib,
        "import_module",
        lambda name: fake_server_module,
    )

    exit_code = mcp_module.main()

    assert exit_code == 0
    assert calls == ["ran"]


def test_mcp_server_attribute_raises_helpful_error_when_extra_is_missing(monkeypatch):
    def fake_import_module(name: str):
        raise ModuleNotFoundError("No module named 'mcp'", name="mcp")

    monkeypatch.setattr(mcp_module.importlib, "import_module", fake_import_module)

    with pytest.raises(RuntimeError, match='pip install "goop-face\\[mcp\\]"'):
        _ = mcp_module.mcp_server
