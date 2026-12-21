"""FastAPI application with MCP discovery transport."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.routes import router
from app.config import Settings, get_settings
from app.logging_config import configure_logging
from app.mcp_server import bind_runtime, build_mcp_server, mcp_http_app
from app.runtime import Runtime, build_runtime

logger = logging.getLogger(__name__)

OPEN_PATHS = {"/health", "/docs", "/openapi.json", "/redoc"}


def create_app(
    settings: Settings | None = None,
    *,
    runtime_factory: Callable | None = None,
) -> FastAPI:
    resolved = settings or get_settings()
    configure_logging(resolved.log_level)
    mcp = build_mcp_server(resolved)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        factory = runtime_factory or build_runtime
        runtime: Runtime = await factory(resolved)
        app.state.runtime = runtime
        bind_runtime(mcp, runtime)
        async with mcp.session_manager.run():
            yield
        await runtime.store.close()

    app = FastAPI(
        title="Inventory Discovery Agent",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = resolved
    app.state.mcp = mcp

    @app.middleware("http")
    async def require_api_token(request: Request, call_next):
        token = resolved.discovery_api_token
        if token and request.url.path not in OPEN_PATHS:
            header = request.headers.get("authorization", "")
            api_token = request.headers.get("x-api-token", "")
            if header != f"Bearer {token}" and api_token != token:
                return JSONResponse(
                    status_code=401,
                    content={"error": {"code": "unauthorized", "message": "Missing or invalid API token"}},
                )
        return await call_next(request)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": "http_error", "message": str(exc.detail)}},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"error": {"code": "validation_error", "message": "Request validation failed", "details": exc.errors()}},
        )

    @app.exception_handler(Exception)
    async def unhandled_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled error", extra={"path": request.url.path})
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "internal_error", "message": "Unexpected server error"}},
        )

    app.include_router(router)
    app.mount("/", mcp_http_app(mcp, resolved))
    return app


app = create_app()
