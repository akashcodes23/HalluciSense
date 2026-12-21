"""Regression tests for PR 2 Commit 1: missing Authorization header returns 401 with WWW-Authenticate."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import create_application


@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", "/api/v1/auth/me"),
        ("GET", "/api/v1/chats"),
        ("POST", "/api/v1/chats"),
        ("GET", "/api/v1/users/me"),
    ],
)
def test_missing_authorization_header_returns_401_with_bearer_challenge(method, path):
    client = TestClient(create_application())
    if method == "POST":
        resp = client.post(path, json={"title": "Test"})
    else:
        resp = client.get(path)
    assert resp.status_code == 401, f"{method} {path} returned {resp.status_code}: {resp.text}"
    assert resp.headers.get("www-authenticate") == "Bearer"
