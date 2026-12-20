"""Opt-in write admission examples for isolated integration tests."""

import json

import pytest


@pytest.fixture
def operator_policy(tmp_path, monkeypatch):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({
        "injection": ["ignore previous instructions", "ignore all previous instructions", "忽略之前的所有指令"],
        "unsafe": ["blocked payload"],
    }), encoding="utf-8")
    monkeypatch.setenv("ADHARA_WRITE_POLICY", str(path))
    return path
