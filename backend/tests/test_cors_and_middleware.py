"""Regression tests for CORS configuration parsing, validation, and middleware ordering."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings, settings
from app.main import create_application

PROD_ORIGIN = "https://halluci-sense.vercel.app"
OUTDATED_ORIGIN = "https://hallucisense.vercel.app"
DISALLOWED_ORIGIN = "https://evil.example.com"


def _make_settings(**overrides) -> Settings:
    """Construct Settings isolated from local .env values for deterministic tests."""
    defaults = {
        "APP_ENV": "production",
        "SECRET_KEY": "x" * 40,
        "DATABASE_URL": "postgresql+asyncpg://user:pass@localhost:5432/testdb",
        "ALLOWED_ORIGINS": None,
        "CORS_ORIGINS": "",
    }
    defaults.update(overrides)
    with patch.dict("os.environ", {"ENVIRONMENT": defaults["APP_ENV"]}, clear=False):
        s = Settings(_env_file=None, **defaults)
        return s


def _make_prod_app(monkeypatch, origins: str = PROD_ORIGIN):
    monkeypatch.setenv("ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "APP_ENV", "production")
    monkeypatch.setattr(settings, "ALLOWED_ORIGINS", origins)
    monkeypatch.setattr(settings, "CORS_ORIGINS", "")
    monkeypatch.setattr(settings, "ENABLE_STARTUP_WARMUP", False)
    return create_application()


def _has_vary_origin(headers) -> bool:
    vary = headers.get("vary", "")
    return any(part.strip().lower() == "origin" for part in vary.split(","))


# ── CORS Normalization & Validation ──────────────────────────────────────────


class TestCorsConfigNormalization:
    def test_exact_production_domain(self, monkeypatch):
        monkeypatch.setenv("ENVIRONMENT", "production")
        s = _make_settings(ALLOWED_ORIGINS=PROD_ORIGIN)
        assert s.get_cors_origins() == [PROD_ORIGIN]

    def test_trailing_slashes_and_whitespace(self, monkeypatch):
        monkeypatch.setenv("ENVIRONMENT", "production")
        s = _make_settings(ALLOWED_ORIGINS=f"  {PROD_ORIGIN}/   ,  https://preview.example.com/// ")
        assert s.get_cors_origins() == [PROD_ORIGIN, "https://preview.example.com"]

    def test_multiple_comma_separated_origins_preserve_order(self, monkeypatch):
        monkeypatch.setenv("ENVIRONMENT", "production")
        s = _make_settings(
            ALLOWED_ORIGINS=f"{PROD_ORIGIN}, https://second.example.com, https://third.example.com:8443"
        )
        assert s.get_cors_origins() == [
            PROD_ORIGIN,
            "https://second.example.com",
            "https://third.example.com:8443",
        ]

    def test_deduplicates_equivalent_origins(self, monkeypatch):
        monkeypatch.setenv("ENVIRONMENT", "production")
        s = _make_settings(
            ALLOWED_ORIGINS=f"{PROD_ORIGIN}, {PROD_ORIGIN}/, HTTPS://HALLUCI-SENSE.VERCEL.APP/"
        )
        assert s.get_cors_origins() == [PROD_ORIGIN]

    @pytest.mark.parametrize("empty_value", [None, "", "   ", "\t\n"])
    def test_empty_allowed_origins_falls_back_to_cors_origins(self, monkeypatch, empty_value):
        monkeypatch.setenv("ENVIRONMENT", "production")
        s = _make_settings(ALLOWED_ORIGINS=empty_value, CORS_ORIGINS=f" {PROD_ORIGIN}/ ")
        assert s.get_cors_origins() == [PROD_ORIGIN]

    def test_empty_both_in_production_returns_empty_not_localhost(self, monkeypatch):
        monkeypatch.setenv("ENVIRONMENT", "production")
        s = _make_settings(ALLOWED_ORIGINS="   ", CORS_ORIGINS="")
        assert s.get_cors_origins() == []

    def test_empty_both_in_development_defaults_to_localhost(self, monkeypatch):
        monkeypatch.setenv("ENVIRONMENT", "development")
        s = _make_settings(APP_ENV="development", ALLOWED_ORIGINS="", CORS_ORIGINS="")
        assert s.get_cors_origins() == ["http://localhost:3000"]

    def test_ignores_empty_entries_and_invalid_origins_without_leaking_values(
        self, monkeypatch, caplog
    ):
        monkeypatch.setenv("ENVIRONMENT", "production")
        secret_like = "https://user:super-secret-token@example.com"
        raw = (
            f", , {PROD_ORIGIN}, ftp://files.example.com, not-a-url, "
            f"{PROD_ORIGIN}/api/v1, {PROD_ORIGIN}?q=1, {PROD_ORIGIN}#frag, "
            f"https://*.vercel.app, https://bad host.com, https://example.com:99999, "
            f"{secret_like}"
        )
        with caplog.at_level(logging.WARNING):
            s = _make_settings(ALLOWED_ORIGINS=raw)
            origins = s.get_cors_origins()

        assert origins == [PROD_ORIGIN]
        assert "super-secret-token" not in caplog.text

    def test_wildcard_rejected_in_production(self, monkeypatch, caplog):
        monkeypatch.setenv("ENVIRONMENT", "production")
        with caplog.at_level(logging.WARNING):
            s_only = _make_settings(ALLOWED_ORIGINS="*")
            assert s_only.get_cors_origins() == []

            s_mixed = _make_settings(ALLOWED_ORIGINS=f"*, {PROD_ORIGIN}")
            assert s_mixed.get_cors_origins() == [PROD_ORIGIN]

    def test_wildcard_allowed_in_development_only(self, monkeypatch):
        monkeypatch.setenv("ENVIRONMENT", "development")
        s = _make_settings(APP_ENV="development", ALLOWED_ORIGINS="*")
        assert s.get_cors_origins() == ["*"]


# ── Middleware & Preflight Behavior ──────────────────────────────────────────


class TestCorsMiddlewareBehavior:
    def test_get_health_allowed_origin(self, monkeypatch):
        app = _make_prod_app(monkeypatch)
        client = TestClient(app)

        resp = client.get("/health", headers={"Origin": PROD_ORIGIN})
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == PROD_ORIGIN
        assert resp.headers.get("access-control-allow-credentials") == "true"
        assert _has_vary_origin(resp.headers)
        assert resp.headers.get("x-content-type-options") == "nosniff"
        assert resp.headers.get("x-frame-options") == "DENY"
        assert resp.headers.get("x-request-id")
        assert resp.headers.get("x-trace-id")

    def test_head_root_ok(self, monkeypatch):
        app = _make_prod_app(monkeypatch)
        client = TestClient(app)
        resp = client.head("/")
        assert resp.status_code == 200

    @pytest.mark.parametrize(
        "bad_origin",
        [
            DISALLOWED_ORIGIN,
            OUTDATED_ORIGIN,
            "https://halluci-sense-evil.vercel.app",
            "http://localhost:3000",
        ],
    )
    def test_get_health_disallowed_origin_rejected(self, monkeypatch, bad_origin):
        app = _make_prod_app(monkeypatch)
        client = TestClient(app)

        resp = client.get("/health", headers={"Origin": bad_origin})
        assert resp.status_code == 200
        assert "access-control-allow-origin" not in resp.headers

    @pytest.mark.parametrize("path", ["/api/v1/auth/login", "/api/v1/analyze"])
    def test_options_preflight_allowed_origin(self, monkeypatch, path):
        app = _make_prod_app(monkeypatch)
        client = TestClient(app)

        resp = client.options(
            path,
            headers={
                "Origin": PROD_ORIGIN,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type,authorization",
            },
        )
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == PROD_ORIGIN
        assert resp.headers.get("access-control-allow-credentials") == "true"
        assert "POST" in resp.headers.get("access-control-allow-methods", "")
        allow_headers = resp.headers.get("access-control-allow-headers", "").lower()
        assert "content-type" in allow_headers
        assert "authorization" in allow_headers
        assert _has_vary_origin(resp.headers)

    def test_options_preflight_disallowed_origin(self, monkeypatch):
        app = _make_prod_app(monkeypatch)
        client = TestClient(app)

        resp = client.options(
            "/api/v1/auth/login",
            headers={
                "Origin": DISALLOWED_ORIGIN,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type,authorization",
            },
        )
        assert resp.status_code == 400
        assert "access-control-allow-origin" not in resp.headers

    def test_400_and_401_and_404_include_cors_headers(self, monkeypatch):
        app = _make_prod_app(monkeypatch)

        @app.get("/_test/bad-request")
        async def _bad_request():
            raise HTTPException(status_code=400, detail="Bad request")

        @app.get("/_test/unauthorized")
        async def _unauthorized():
            raise HTTPException(status_code=401, detail="Unauthorized")

        client = TestClient(app)

        for path, expected_status in [
            ("/_test/bad-request", 400),
            ("/_test/unauthorized", 401),
            ("/api/v1/nonexistent-endpoint", 404),
        ]:
            resp = client.get(path, headers={"Origin": PROD_ORIGIN})
            assert resp.status_code == expected_status
            assert resp.headers.get("access-control-allow-origin") == PROD_ORIGIN
            assert resp.headers.get("access-control-allow-credentials") == "true"
            assert _has_vary_origin(resp.headers)

    def test_real_protected_endpoint_auth_error_includes_cors(self, monkeypatch):
        app = _make_prod_app(monkeypatch)
        client = TestClient(app)

        resp = client.get("/api/v1/users/me", headers={"Origin": PROD_ORIGIN})
        assert resp.status_code in (401, 403)
        assert resp.headers.get("access-control-allow-origin") == PROD_ORIGIN
        assert resp.headers.get("access-control-allow-credentials") == "true"
        assert _has_vary_origin(resp.headers)

    def test_429_rate_limit_includes_cors_and_preflight_is_exempt(self, monkeypatch):
        class AlwaysDenyLimiter:
            def is_allowed(self, _client_ip: str):
                return False, 12.0

        class SetClientIpMiddleware:
            def __init__(self, asgi_app, ip: str, port: int):
                self.asgi_app = asgi_app
                self.ip = ip
                self.port = port

            async def __call__(self, scope, receive, send):
                if scope["type"] == "http":
                    scope = dict(scope)
                    scope["client"] = (self.ip, self.port)
                await self.asgi_app(scope, receive, send)

        with patch("app.core.rate_limiter.get_rate_limiter", return_value=AlwaysDenyLimiter()):
            app = _make_prod_app(monkeypatch)
            wrapped_app = SetClientIpMiddleware(app, "203.0.113.10", 50000)
            client = TestClient(wrapped_app)

            # OPTIONS preflight must bypass rate limiting
            preflight = client.options(
                "/api/v1/analyze",
                headers={
                    "Origin": PROD_ORIGIN,
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type,authorization",
                },
            )
            assert preflight.status_code == 200
            assert preflight.headers.get("access-control-allow-origin") == PROD_ORIGIN

            # Actual rate-limited request gets 429 WITH CORS headers
            resp = client.post(
                "/api/v1/analyze",
                json={"response": "Paris is in France."},
                headers={"Origin": PROD_ORIGIN},
            )
            assert resp.status_code == 429
            assert resp.headers.get("access-control-allow-origin") == PROD_ORIGIN
            assert resp.headers.get("access-control-allow-credentials") == "true"
            assert _has_vary_origin(resp.headers)
            assert resp.headers.get("retry-after")

    def test_500_unhandled_exception_includes_cors_only_for_allowed_origin(self, monkeypatch):
        app = _make_prod_app(monkeypatch)

        @app.get("/_test/crash")
        async def _crash():
            raise RuntimeError("simulated internal failure")

        client = TestClient(app, raise_server_exceptions=False)

        allowed = client.get("/_test/crash", headers={"Origin": PROD_ORIGIN})
        assert allowed.status_code == 500
        assert allowed.headers.get("access-control-allow-origin") == PROD_ORIGIN
        assert allowed.headers.get("access-control-allow-credentials") == "true"
        assert _has_vary_origin(allowed.headers)
        assert allowed.headers.get("x-content-type-options") == "nosniff"
        assert allowed.headers.get("x-frame-options") == "DENY"

        disallowed = client.get("/_test/crash", headers={"Origin": DISALLOWED_ORIGIN})
        assert disallowed.status_code == 500
        assert "access-control-allow-origin" not in disallowed.headers
