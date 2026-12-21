import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import health
from app.channels.web import router as web_router
from app.channels.whatsapp import router as whatsapp_router
from app.config import Settings, get_settings
from app.container import Container, build_container
from app.core.errors import AppError
from app.core.logging import get_logger, setup_logging

logger = get_logger(__name__)


def create_app(settings: Settings | None = None, container: Container | None = None) -> FastAPI:
    settings = settings or (container.settings if container else get_settings())
    setup_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.container = container or build_container(settings)
        try:
            await app.state.container.knowledge.build()
        except Exception as exc:
            # Don't block startup (e.g. Ollama not running yet); indexing retries on the first question.
            logger.warning("knowledge not indexed at startup; will retry on first question", extra={"error": str(exc)})
        warm_up = asyncio.create_task(_warm_up_voice(app.state.container))
        logger.info("started", extra={"chat_model": settings.chat_model, "environment": settings.environment})
        try:
            yield
        finally:
            warm_up.cancel()
            await app.state.container.aclose()

    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs" if settings.environment == "development" else None,
        redoc_url=None,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_methods=["POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    _register_error_handlers(app)

    app.include_router(health.router)
    app.include_router(web_router.router)
    app.include_router(whatsapp_router.router)
    return app


async def _warm_up_voice(container: Container) -> None:
    """Loads the speech models in the background (the first time this also downloads ~2 GB)."""
    engines = [e for e in (container.speech_to_text, container.text_to_speech) if e is not None]
    if not engines:
        return
    try:
        for engine in engines:
            await engine.warm_up()
        logger.info("voice models ready")
    except Exception as exc:
        # Not fatal: models load again on the first voice note.
        logger.warning("could not load voice models at startup", extra={"error": repr(exc)})


def _register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        if exc.status_code >= 500:
            logger.error(str(exc), extra={"code": exc.code, "path": request.url.path})
        return JSONResponse({"error": exc.public_message, "code": exc.code}, status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            {"error": "Invalid request. Please type a question.", "code": "VALIDATION_ERROR", "details": exc.errors()},
            status_code=422,
        )


app = create_app()
