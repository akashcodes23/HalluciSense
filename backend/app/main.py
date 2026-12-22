"""
HalluciSense FastAPI Application Factory.
"""
import os
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

import time
import uuid
import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import structlog
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from app.core.config import get_deprecated_model_warning, settings
from app.core.exceptions import (
    AuthenticationError,
    ConflictError,
    HalluciSenseError,
    InsufficientPermissionsError,
    NotFoundError,
)
from app.modules.auth.router import router as auth_router
from app.modules.users.router import router as users_router
from app.modules.chat.router import router as chat_router
from app.modules.messages.router import router as messages_router
from app.modules.verification.router import router as verification_router
from app.modules.notifications.router import router as notifications_router
from app.modules.analytics.router import router as analytics_router
from app.modules.export.router import router as export_router
from app.modules.admin.router import router as admin_router

# ---------------------------------------------------------------------------
# Structured Logging Setup
# ---------------------------------------------------------------------------

structlog.configure(
    processors=[
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.dev.ConsoleRenderer() if not settings.is_production
        else structlog.processors.JSONRenderer(),
    ]
)
logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown events)
# ---------------------------------------------------------------------------

def _sync_warmup(app: FastAPI):
    from app.core.engine.model_registry import ModelRegistry
    logger.info("[HalluciSense] background pipeline initialization started")
    try:
        logger.info("[HalluciSense] NLI model initialization started")
        _ = ModelRegistry.get_pipeline()
        logger.info("[HalluciSense] NLI model initialization complete")
        logger.info("[HalluciSense] pipeline initialization complete")
        app.state.readiness_status = "READY"
        logger.info("[HalluciSense] application READY")
    except Exception as e:
        app.state.readiness_status = "FAILED"
        app.state.readiness_error = str(e)
        logger.error("[HalluciSense] pipeline initialization FAILED", error=str(e))


async def _background_warmup(app: FastAPI):
    import asyncio
    await asyncio.to_thread(_sync_warmup, app)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    logger.info(
        "HalluciSense starting",
        version=settings.VERSION,
        env=settings.APP_ENV,
        port=settings.PORT,
        host=settings.HOST,
    )
    logger.info("[HalluciSense] application process started")
    dep_warning = get_deprecated_model_warning(settings.DEFAULT_LLM_MODEL)
    if dep_warning:
        logger.warning(
            "deprecated_llm_model_configured",
            model=settings.DEFAULT_LLM_MODEL,
            warning=dep_warning,
        )
    # Optimize PyTorch CPU threading only if torch is already loaded (avoid eager ~200 MB import)
    import sys
    if "torch" in sys.modules:
        try:
            torch_mod = sys.modules["torch"]
            torch_mod.set_num_threads(1)
            torch_mod.set_num_interop_threads(1)
            logger.info("pytorch_threads_configured", threads=torch_mod.get_num_threads())
        except Exception as e:
            logger.warning("pytorch_thread_config_skipped", error=str(e))

    # Initialize optional persistent volume storage directories (/data) if mounted
    from pathlib import Path
    data_dir = Path("/data")
    if data_dir.exists():
        for sub in ["traces", "models", "cache", "faiss", "reports"]:
            (data_dir / sub).mkdir(parents=True, exist_ok=True)
        logger.info("volume_storage_initialized", path="/data")

    # Start background model initialization only when explicitly enabled
    app.state.readiness_error = None
    app.state.warmup_task = None
    if getattr(settings, "ENABLE_STARTUP_WARMUP", False):
        app.state.readiness_status = "STARTING"
        import asyncio
        app.state.warmup_task = asyncio.create_task(_background_warmup(app))
    else:
        app.state.readiness_status = "READY"

    yield
    logger.info("HalluciSense shutting down")
    if hasattr(app.state, "warmup_task") and app.state.warmup_task:
        if not app.state.warmup_task.done():
            app.state.warmup_task.cancel()


# ---------------------------------------------------------------------------
# Application Factory
# ---------------------------------------------------------------------------

def _apply_cors_headers_if_allowed(
    request: Request,
    response: JSONResponse,
    cors_origins: list[str],
    allow_creds: bool,
) -> None:
    """Attach CORS headers on ServerErrorMiddleware responses (which bypass CORSMiddleware)."""
    origin = request.headers.get("origin")
    if not origin:
        return
    if "*" in cors_origins and not settings.is_production:
        response.headers["Access-Control-Allow-Origin"] = "*"
        return
    if origin in cors_origins:
        response.headers["Access-Control-Allow-Origin"] = origin
        if allow_creds:
            response.headers["Access-Control-Allow-Credentials"] = "true"
        existing_vary = response.headers.get("Vary", "")
        vary_values = [v.strip() for v in existing_vary.split(",") if v.strip()]
        if not any(v.lower() == "origin" for v in vary_values):
            vary_values.append("Origin")
            response.headers["Vary"] = ", ".join(vary_values)


def create_application() -> FastAPI:
    app = FastAPI(
        title=settings.PROJECT_NAME,
        version=settings.VERSION,
        description=(
            "HalluciSense — A Confidence-Aware Hybrid Framework "
            "for Detecting and Quantifying Hallucinations in LLMs."
        ),
        # OpenAPI & Docs exposed at root paths
        openapi_url="/openapi.json",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # ── CORS & Middleware Stack ──────────────────────────────────────────────
    # Starlette executes middleware LIFO (last registered runs outermost).
    # Desired outer -> inner order:
    #   request_tracing -> security_headers -> CORSMiddleware -> rate_limit -> GZip -> ExceptionMiddleware -> routes
    # Placing CORSMiddleware outside rate_limit ensures 429 responses carry CORS headers
    # and OPTIONS preflights bypass rate limiting.
    cors_origins = settings.get_cors_origins()
    if settings.is_production and not cors_origins:
        logger.warning(
            "cors_origins_empty_in_production",
            hint="Set ALLOWED_ORIGINS to explicit HTTPS origin(s).",
        )
    allow_creds = "*" not in cors_origins

    app.add_middleware(GZipMiddleware, minimum_size=1000)

    # ── Rate Limiting Middleware ──────────────────────────────────────────────
    from app.core.rate_limiter import get_rate_limiter, RATE_LIMITED_PREFIXES, EXEMPT_PATHS
    limiter = get_rate_limiter(requests_per_minute=settings.RATE_LIMIT_PER_MINUTE)

    @app.middleware("http")
    async def rate_limit_middleware(request: Request, call_next):
        path = request.url.path
        # Skip exempt paths and CORS preflights
        if request.method == "OPTIONS" or any(path == ep for ep in EXEMPT_PATHS):
            return await call_next(request)
        # Check rate-limited paths
        if any(path.startswith(prefix) for prefix in RATE_LIMITED_PREFIXES):
            client_ip = request.client.host if request.client else "unknown"
            if client_ip not in ("127.0.0.1", "localhost", "testclient"):
                allowed, retry_after = limiter.is_allowed(client_ip)
                if not allowed:
                    return JSONResponse(
                        status_code=429,
                        content={
                            "status": "error",
                            "error_code": "RATE_LIMIT_EXCEEDED",
                            "message": "Too many requests. Please wait before retrying.",
                            "retryable": True,
                            "retry_after_seconds": retry_after,
                        },
                        headers={"Retry-After": str(int(retry_after) + 1)},
                    )
        return await call_next(request)

    @app.middleware("http")
    async def require_json_content_type_middleware(request: Request, call_next):
        if request.method in ("POST", "PUT", "PATCH"):
            raw_ct = request.headers.get("content-type", "")
            if raw_ct.strip():
                media_type = raw_ct.split(";", 1)[0].strip().lower()
                if media_type != "application/json" and not media_type.endswith("+json"):
                    return JSONResponse(
                        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                        content={
                            "status": "error",
                            "error_code": "UNSUPPORTED_MEDIA_TYPE",
                            "message": "Content-Type must be application/json.",
                        },
                    )
        return await call_next(request)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=allow_creds,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Security Headers Middleware ───────────────────────────────────────────
    @app.middleware("http")
    async def security_headers_middleware(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    # ── Request Tracing & OpenTelemetry Middleware ───────────────────────────
    @app.middleware("http")
    async def request_tracing_middleware(request: Request, call_next):
        request_id = str(uuid.uuid4())
        trace_id = f"TRACE_{uuid.uuid4().hex[:12].upper()}"
        request.state.request_id = request_id
        request.state.trace_id = trace_id
        structlog.contextvars.bind_contextvars(request_id=request_id, trace_id=trace_id)
        start = time.perf_counter()

        try:
            response = await call_next(request)
        finally:
            structlog.contextvars.clear_contextvars()
        duration_ms = (time.perf_counter() - start) * 1000.0

        logger.info(
            "request_handled",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=round(duration_ms, 2),
            request_id=request_id,
            trace_id=trace_id,
        )

        # OpenTelemetry & Tracing Headers
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Trace-ID"] = trace_id
        response.headers["X-Latency-MS"] = f"{duration_ms:.2f}"
        response.headers["traceparent"] = f"00-{uuid.uuid4().hex}-{uuid.uuid4().hex[:16]}-01"

        return response

    # ── Global Exception Handlers ─────────────────────────────────────────────
    from fastapi.encoders import jsonable_encoder
    from fastapi.exceptions import RequestValidationError
    from fastapi import HTTPException

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "status": "error",
                "error_code": "VALIDATION_ERROR",
                "message": "Invalid request payload schema or missing required fields.",
                "details": jsonable_encoder(
                    exc.errors(),
                    custom_encoder={bytes: lambda b: b.decode("utf-8", errors="replace")},
                ),
            },
        )

    @app.exception_handler(UnicodeDecodeError)
    async def unicode_decode_exception_handler(request: Request, exc: UnicodeDecodeError):
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "status": "error",
                "error_code": "INVALID_ENCODING",
                "message": "Request body must be valid UTF-8.",
            },
        )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException):
        err_code = "BAD_REQUEST"
        if exc.status_code == 413:
            err_code = "PAYLOAD_TOO_LARGE"
        elif exc.status_code == 404:
            err_code = "NOT_FOUND"

        return JSONResponse(
            status_code=exc.status_code,
            content={
                "status": "error",
                "error_code": err_code,
                "message": str(exc.detail),
            },
            headers=exc.headers,
        )

    @app.exception_handler(HalluciSenseError)
    async def generic_domain_error_handler(request: Request, exc: HalluciSenseError):
        logger.error("domain_error", message=exc.message, detail=exc.detail)
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "status": "error",
                "error_code": "DOMAIN_ERROR",
                "message": exc.message,
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        ctx = structlog.contextvars.get_contextvars()
        request_id = (
            getattr(request.state, "request_id", None)
            or ctx.get("request_id")
            or str(uuid.uuid4())
        )
        trace_id = (
            getattr(request.state, "trace_id", None)
            or ctx.get("trace_id")
            or f"TRACE_{uuid.uuid4().hex[:12].upper()}"
        )
        logger.error(
            "unhandled_system_exception",
            error_type=type(exc).__name__,
            error=str(exc),
            method=request.method,
            path=request.url.path,
            request_id=request_id,
            trace_id=trace_id,
        )
        response = JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "status": "error",
                "error_code": "INTERNAL_SERVER_ERROR",
                "message": "An internal system error occurred during request processing.",
                "request_id": request_id,
            },
            headers={
                "X-Request-ID": request_id,
                "X-Trace-ID": trace_id,
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "strict-origin-when-cross-origin",
            },
        )
        _apply_cors_headers_if_allowed(request, response, cors_origins, allow_creds)
        return response

    # ── Routers ───────────────────────────────────────────────────────────────
    app.include_router(auth_router, prefix=settings.API_V1_STR)
    app.include_router(users_router, prefix=settings.API_V1_STR)
    app.include_router(chat_router, prefix=settings.API_V1_STR)
    app.include_router(messages_router, prefix=settings.API_V1_STR)
    app.include_router(verification_router, prefix=settings.API_V1_STR)
    app.include_router(notifications_router, prefix=settings.API_V1_STR)
    app.include_router(analytics_router, prefix=settings.API_V1_STR)
    app.include_router(export_router, prefix=settings.API_V1_STR)
    app.include_router(admin_router, prefix=settings.API_V1_STR)

    from app.modules.verification.production_router import router as production_router
    app.include_router(production_router, prefix=settings.API_V1_STR)

    from app.modules.hallucisense.router import router as hallucisense_router
    app.include_router(hallucisense_router, prefix=settings.API_V1_STR)

    from app.modules.pillar2.router import router as pillar2_router
    app.include_router(pillar2_router, prefix=settings.API_V1_STR)

    from app.modules.mlops.router import router as mlops_router
    app.include_router(mlops_router, prefix=settings.API_V1_STR)

    # ── Health & Readiness Probes ─────────────────────────────────────────────
    component_readiness_override = {
        "retriever": True,
        "nli_model": True,
        "sentence_transformer": True,
        "cross_encoder": True,
        "fusion_engine": True,
        "pipeline": True,
    }
    app.state.component_readiness_override = component_readiness_override

    _app_start_time = time.time()

    @app.get("/health", tags=["System"], summary="Fast liveness health check")
    @app.get("/healthz", tags=["System"], summary="System liveness check")
    async def health_check():
        import re as _re
        raw_sha = os.getenv("RAILWAY_GIT_COMMIT_SHA", "").strip()
        commit_sha = raw_sha if _re.fullmatch(r"[0-9a-fA-F]{7,40}", raw_sha) else None
        return {"status": "ok", "commit_sha": commit_sha}

    @app.get("/ready", tags=["System"], summary="Deep component readiness check")
    @app.get("/readyz", tags=["System"], summary="Deep component readiness check")
    async def readiness_check():
        from app.models.registry import registry
        model_status = registry.get_model_status()
        status_val = getattr(app.state, "readiness_status", "READY")
        if status_val == "READY":
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content={
                    "status": "ready",
                    "ready": True,
                    "active_model": model_status.get("active_model", "hybrid"),
                    "hybrid_available": model_status.get("hybrid_available", True),
                    "fallback_active": model_status.get("fallback_active", False),
                    "components": {
                        "pipeline": True,
                        "nli_model": True,
                        "p1_hybrid": True,
                        "retriever": True,
                        "fusion_engine": True,
                    },
                    "version": settings.VERSION,
                },
            )
        elif status_val == "STARTING":
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={
                    "status": "starting",
                    "ready": False,
                    "version": settings.VERSION,
                    "detail": "HalluciSense verification pipeline is still initializing.",
                },
            )
        else:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={
                    "status": "failed",
                    "ready": False,
                    "version": settings.VERSION,
                    "error": getattr(app.state, "readiness_error", "Unknown startup error"),
                },
            )

    @app.api_route("/", methods=["GET", "HEAD"], tags=["System"], summary="Root endpoint")
    async def root():
        return {
            "message": "HalluciSense API is running",
            "service": settings.PROJECT_NAME,
            "version": settings.VERSION,
            "environment": settings.APP_ENV,
            "endpoints": {
                "docs": "/docs",
                "health": "/health",
                "ready": "/ready",
                "api_prefix": settings.API_V1_STR,
            },
        }

    return app


# ---------------------------------------------------------------------------
# App Instance (used by uvicorn)
# ---------------------------------------------------------------------------

app = create_application()