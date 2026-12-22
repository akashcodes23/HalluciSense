"""Tests for /health returning RAILWAY_GIT_COMMIT_SHA safely."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import create_application


def test_health_includes_valid_railway_commit_sha(monkeypatch):
    sha = "b26ba837d5fcfa895329af39347c230e5c2cc903"
    monkeypatch.setenv("RAILWAY_GIT_COMMIT_SHA", sha)
    client = TestClient(create_application())
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "commit_sha": sha}


def test_health_returns_null_when_commit_sha_unset_or_non_hex(monkeypatch):
    monkeypatch.delenv("RAILWAY_GIT_COMMIT_SHA", raising=False)
    client = TestClient(create_application())
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "commit_sha": None}

    # Non-SHA values (e.g. accidental secrets) must never be echoed
    monkeypatch.setenv("RAILWAY_GIT_COMMIT_SHA", "sk-secret-value-not-a-sha")
    resp_bad = client.get("/health")
    assert resp_bad.status_code == 200
    assert resp_bad.json() == {"status": "ok", "commit_sha": None}
