"""
Security utilities: password hashing, JWT creation and verification.
All functions are pure — no database or network calls.
"""
from datetime import datetime, timedelta, timezone
import re
from typing import Any, Optional
from uuid import UUID

from fastapi import Request, Response
from jose import JWTError, jwt
from passlib.context import CryptContext
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
import structlog

from app.core.config import settings

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Password Hashing
# ---------------------------------------------------------------------------

import bcrypt

def hash_password(plain_password: str) -> str:
    """Hash a plain-text password using bcrypt."""
    salt = bcrypt.gensalt()
    hashed_bytes = bcrypt.hashpw(plain_password.encode('utf-8'), salt)
    return hashed_bytes.decode('utf-8')


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Return True if plain_password matches the stored bcrypt hash."""
    return bcrypt.checkpw(
        plain_password.encode('utf-8'), 
        hashed_password.encode('utf-8')
    )


# ---------------------------------------------------------------------------
# JWT Tokens
# ---------------------------------------------------------------------------

def _create_token(
    subject: str,
    token_type: str,
    expires_delta: timedelta,
    extra_claims: Optional[dict[str, Any]] = None,
) -> str:
    """
    Low-level JWT factory.
    'sub'  — user UUID (string)
    'type' — 'access' | 'refresh'
    'iat'  — issued-at (UTC)
    'exp'  — expiry (UTC)
    """
    now = datetime.now(tz=timezone.utc)
    payload: dict[str, Any] = {
        "sub": subject,
        "type": token_type,
        "iat": now,
        "exp": now + expires_delta,
    }
    if extra_claims:
        payload.update(extra_claims)

    return jwt.encode(payload, settings.SECRET_KEY, algorithm=settings.ALGORITHM)


def create_access_token(user_id: UUID, role: str = "USER") -> str:
    """Issue a short-lived access token (default 15 min)."""
    return _create_token(
        subject=str(user_id),
        token_type="access",
        expires_delta=settings.access_token_delta,
        extra_claims={"role": role},
    )


def create_refresh_token(user_id: UUID) -> str:
    """Issue a long-lived refresh token (default 7 days)."""
    return _create_token(
        subject=str(user_id),
        token_type="refresh",
        expires_delta=settings.refresh_token_delta,
    )


def decode_token(token: str) -> dict[str, Any]:
    """
    Decode and validate a JWT. Raises JWTError on any failure.
    Callers should catch JWTError and map to HTTP 401.
    """
    return jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])


def get_token_subject(token: str) -> Optional[str]:
    """
    Extract the 'sub' claim from a token without raising.
    Returns None on any decode error.
    """
    try:
        payload = decode_token(token)
        return payload.get("sub")
    except JWTError:
        return None


# ---------------------------------------------------------------------------
# Hardened Enterprise Security Middleware & Input Sanitization
# ---------------------------------------------------------------------------


class HardenedSecurityMiddleware(BaseHTTPMiddleware):
    """
    Middleware applying Helmet headers, XSS/SQLi sanitization, and request tracking.
    """

    SQLI_PATTERNS = re.compile(
        r"(\b(SELECT|INSERT|UPDATE|DELETE|DROP|ALTER|EXEC|UNION|TRUNCATE)\b)|(--)|(;--)|(/\*)|(\*/)",
        re.IGNORECASE,
    )
    XSS_PATTERNS = re.compile(
        r"(<script.*?>.*?</script>)|(javascript:)|(onload=)|(onerror=)|(<iframe.*?>)",
        re.IGNORECASE,
    )

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        # 1. Input Sanitization Check on Query Parameters
        query_str = str(request.query_params)
        if self.SQLI_PATTERNS.search(query_str):
            logger.warning("sqli_attempt_blocked", client_ip=request.client.host if request.client else "unknown")
            return Response(content="Malicious payload detected", status_code=400)
        if self.XSS_PATTERNS.search(query_str):
            logger.warning("xss_attempt_blocked", client_ip=request.client.host if request.client else "unknown")
            return Response(content="Malicious script detected", status_code=400)

        # 2. Execute Request
        response = await call_next(request)

        # 3. Apply Helmet Security Headers
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; object-src 'none';"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"

        return response


class InputSanitizer:
    """Sanitizes user input strings against HTML/script injection."""

    @staticmethod
    def sanitize_text(text: str) -> str:
        """Strip raw HTML tags and dangerous script substrings."""
        clean = re.sub(r"<[^>]*>", "", text)
        clean = clean.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        return clean.strip()
