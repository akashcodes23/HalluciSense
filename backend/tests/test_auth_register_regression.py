"""Regression tests for PR 1 (D1): auth registration, migrations on startup, and 500 JSON contract."""

from __future__ import annotations

import json
import os
import re
import secrets
import sqlite3
import subprocess
import sys
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings
from app.database.session import get_db
from app.main import create_application


def _extract_dockerfile_cmd_line() -> str:
    dockerfile = (BACKEND_DIR / "Dockerfile").read_text(encoding="utf-8")
    matches = re.findall(r"^CMD\s+(.+)$", dockerfile, flags=re.MULTILINE)
    assert matches, "backend/Dockerfile must define a CMD instruction"
    return matches[-1].strip()


def _parse_dockerfile_shell_command(cmd_line: str) -> str:
    parsed = json.loads(cmd_line)
    assert parsed[:2] == ["sh", "-c"], f"Expected exec-form shell CMD, got: {parsed}"
    return parsed[2]


@pytest.fixture
def migrated_sqlite_client(tmp_path, monkeypatch):
    """Build a production-mode FastAPI app wired to a fresh Alembic-migrated SQLite DB."""
    db_file = tmp_path / "auth_regression.db"
    db_url = f"sqlite+aiosqlite:///{db_file}"

    env = os.environ.copy()
    env.update(
        {
            "APP_ENV": "production",
            "ENVIRONMENT": "production",
            "ALLOW_SQLITE_IN_PRODUCTION": "true",
            "SECRET_KEY": secrets.token_hex(32),
            "DATABASE_URL": db_url,
            "ALLOWED_ORIGINS": "https://halluci-sense.vercel.app,http://localhost:3000",
            "ENABLE_STARTUP_WARMUP": "false",
        }
    )

    result = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=str(BACKEND_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"alembic upgrade head failed: {result.stderr}"

    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "APP_ENV", "production")
    monkeypatch.setattr(settings, "SECRET_KEY", env["SECRET_KEY"])
    monkeypatch.setattr(settings, "ALLOW_SQLITE_IN_PRODUCTION", True)
    monkeypatch.setattr(settings, "ALLOWED_ORIGINS", env["ALLOWED_ORIGINS"])
    monkeypatch.setattr(settings, "CORS_ORIGINS", "")
    monkeypatch.setattr(settings, "ENABLE_STARTUP_WARMUP", False)

    engine = create_async_engine(db_url, connect_args={"check_same_thread": False})
    session_factory = async_sessionmaker(
        bind=engine, class_=AsyncSession, expire_on_commit=False
    )

    async def _override_get_db():
        async with session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    app = create_application()
    app.dependency_overrides[get_db] = _override_get_db

    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, db_file

    import asyncio

    asyncio.run(engine.dispose())


def test_dockerfile_cmd_runs_alembic_upgrade_before_uvicorn(tmp_path):
    """
    Regression test for D1:
    If Railway invokes backend/Dockerfile CMD directly instead of railway.toml
    startCommand, migrations must still run before uvicorn binds the port.
    """
    shell_cmd = _parse_dockerfile_shell_command(_extract_dockerfile_cmd_line())
    assert "alembic upgrade head" in shell_cmd, (
        f"Dockerfile CMD does not run 'alembic upgrade head': {shell_cmd}"
    )
    assert "uvicorn app.main:app" in shell_cmd
    assert shell_cmd.index("alembic upgrade head") < shell_cmd.index("uvicorn app.main:app")

    db_file = tmp_path / "fresh_cmd.db"
    env = os.environ.copy()
    env.update(
        {
            "APP_ENV": "production",
            "ENVIRONMENT": "production",
            "ALLOW_SQLITE_IN_PRODUCTION": "true",
            "SECRET_KEY": secrets.token_hex(32),
            "DATABASE_URL": f"sqlite+aiosqlite:///{db_file}",
        }
    )
    # Run the migration segment extracted from the Dockerfile CMD.
    migration_cmd = shell_cmd.split("&&", 1)[0].strip().replace(
        "alembic", f'"{sys.executable}" -m alembic', 1
    )
    proc = subprocess.run(
        migration_cmd,
        shell=True,
        cwd=str(BACKEND_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Migration command failed: {proc.stderr}"

    conn = sqlite3.connect(str(db_file))
    try:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    finally:
        conn.close()
    assert {"users", "chats", "messages", "verification_reports"}.issubset(tables)


def test_unhandled_exception_returns_clean_json_with_request_id(monkeypatch):
    """Unexpected 500 errors must include request_id (body + header) and leak no internals."""
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "APP_ENV", "production")
    monkeypatch.setattr(settings, "ALLOWED_ORIGINS", "https://halluci-sense.vercel.app")
    monkeypatch.setattr(settings, "CORS_ORIGINS", "")
    monkeypatch.setattr(settings, "ENABLE_STARTUP_WARMUP", False)

    app = create_application()

    @app.get("/_test/internal-boom")
    async def _boom():
        raise RuntimeError("secret internal failure at /app/private/db.py")

    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.get("/_test/internal-boom")

    assert resp.status_code == 500
    body = resp.json()
    assert body["status"] == "error"
    assert body["error_code"] == "INTERNAL_SERVER_ERROR"
    assert "request_id" in body and body["request_id"]
    uuid.UUID(body["request_id"])
    assert resp.headers.get("x-request-id") == body["request_id"]
    assert resp.headers.get("x-trace-id", "").startswith("TRACE_")
    text = resp.text
    assert "RuntimeError" not in text
    assert "Traceback" not in text
    assert "/app/private/db.py" not in text


def test_register_new_user_returns_201_with_documented_schema(migrated_sqlite_client):
    client, _ = migrated_sqlite_client
    resp = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Jane Tester",
            "email": "Jane.Tester@Example.com",
            "password": "ValidPassword1!",
        },
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()
    assert set(data.keys()) == {"tokens", "user"}
    assert data["tokens"]["token_type"] == "bearer"
    assert data["tokens"]["access_token"]
    assert data["tokens"]["refresh_token"]
    assert set(data["user"].keys()) == {
        "id",
        "email",
        "full_name",
        "role",
        "preferred_model",
        "is_verified",
    }
    assert data["user"]["email"] == "jane.tester@example.com"
    assert data["user"]["full_name"] == "Jane Tester"
    assert data["user"]["role"] == "USER"
    assert data["user"]["is_verified"] is False


def test_duplicate_email_returns_409_sequential_and_integrity_race(migrated_sqlite_client):
    client, _ = migrated_sqlite_client
    payload = {
        "full_name": "Dup User",
        "email": "dup@example.com",
        "password": "ValidPassword1!",
    }
    first = client.post("/api/v1/auth/register", json=payload)
    assert first.status_code == 201

    second = client.post("/api/v1/auth/register", json=payload)
    assert second.status_code == 409, second.text

    # Simulate a concurrent race where email_exists passes before UNIQUE constraint triggers.
    with patch(
        "app.modules.auth.router.AuthService.register",
        new=AsyncMock(
            side_effect=IntegrityError("INSERT INTO users ...", {}, Exception("UNIQUE"))
        ),
    ):
        race = client.post(
            "/api/v1/auth/register",
            json={
                "full_name": "Race User",
                "email": "race@example.com",
                "password": "ValidPassword1!",
            },
        )
    assert race.status_code == 409, race.text


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"full_name": "No Upper", "email": "a@example.com", "password": "alllowercase1!"},
        {"full_name": "No Digit", "email": "b@example.com", "password": "NoDigitsHere!"},
        {"full_name": "Short Pw", "email": "c@example.com", "password": "Sh1"},
        {"full_name": "Bad Email", "email": "not-an-email", "password": "ValidPassword1!"},
        {"email": "missing-name@example.com", "password": "ValidPassword1!"},
    ],
)
def test_register_invalid_payload_returns_422(migrated_sqlite_client, bad_payload):
    client, _ = migrated_sqlite_client
    resp = client.post("/api/v1/auth/register", json=bad_payload)
    assert resp.status_code == 422, resp.text


def test_register_login_create_chat_persistence_round_trip(migrated_sqlite_client):
    client, _ = migrated_sqlite_client
    email = "roundtrip@example.com"
    password = "ValidPassword1!"

    reg = client.post(
        "/api/v1/auth/register",
        json={"full_name": "Round Trip", "email": email, "password": password},
    )
    assert reg.status_code == 201, reg.text

    login = client.post(
        "/api/v1/auth/login",
        json={"email": email, "password": password},
    )
    assert login.status_code == 200, login.text
    access_token = login.json()["tokens"]["access_token"]
    headers = {"Authorization": f"Bearer {access_token}"}

    me = client.get("/api/v1/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["email"] == email

    created = client.post(
        "/api/v1/chats",
        json={"title": "PR1 Persistence Check"},
        headers=headers,
    )
    assert created.status_code == 201, created.text
    chat_id = created.json()["id"]

    listed = client.get("/api/v1/chats", headers=headers)
    assert listed.status_code == 200
    assert listed.json()["total"] == 1
    assert listed.json()["items"][0]["id"] == chat_id

    fetched = client.get(f"/api/v1/chats/{chat_id}", headers=headers)
    assert fetched.status_code == 200
    assert fetched.json()["title"] == "PR1 Persistence Check"
