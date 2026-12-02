from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
import logging

from .core.config import settings
from .api.endpoints import router as api_router
from .services.ocr_service import ocr_service

logging.basicConfig(
    level=logging.INFO if not settings.DEBUG else logging.DEBUG,
    format="%(asctime)s - [%(levelname)s] - %(name)s - %(message)s"
)
# Suppress verbose Pillow/HTTP debug logs in production
for _noisy_logger in ("PIL", "PIL.TiffImagePlugin", "PIL.PngImagePlugin", "httpcore", "httpx", "multipart"):
    logging.getLogger(_noisy_logger).setLevel(logging.WARNING if not settings.DEBUG else logging.INFO)
logger = logging.getLogger("plant_disease_backend")

def create_application() -> FastAPI:
    app = FastAPI(
        title=settings.PROJECT_NAME,
        version=settings.VERSION,
        description=(
            "Backend API for the Geo-Aware Multimodal AI Framework for Plant Disease "
            "Risk Prediction Using Deep Learning and Retrieval-Augmented Generation."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json"
    )

    # Ensure localhost:3000, 127.0.0.1:3000, and any configured FRONTEND_URL are allowed in CORS
    configured_origins = settings.CORS_ORIGINS if isinstance(settings.CORS_ORIGINS, list) else []
    extra_origins = []
    if settings.FRONTEND_URL:
        frontend_origin = settings.FRONTEND_URL.strip().rstrip("/")
        if frontend_origin and not frontend_origin.startswith(("http://", "https://")):
            frontend_origin = f"https://{frontend_origin}"
        if frontend_origin:
            extra_origins.append(frontend_origin)

    allowed_origins = list(dict.fromkeys([
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        *configured_origins,
        *extra_origins,
    ]))

    # CORS configuration (registered before routes so preflight OPTIONS and all responses get CORS headers)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_origin_regex=r"^https://[a-zA-Z0-9-]+\.onrender\.com$" if settings.ALLOW_RENDER_ORIGINS else None,
        allow_credentials=True,
        allow_methods=["OPTIONS", "GET", "POST", "PUT", "DELETE", "PATCH"],
        allow_headers=["*"],
        expose_headers=["*"],
    )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        logger.warning(f"Validation error on {request.method} {request.url.path}: {exc.errors()}")
        return JSONResponse(
            status_code=422,
            content={
                "detail": "Invalid request payload or form data.",
                "errors": exc.errors(),
            },
        )

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.exception(f"Unhandled server error on {request.method} {request.url.path}: {exc}")
        return JSONResponse(
            status_code=500,
            content={
                "detail": f"Internal server error: {str(exc)}",
            },
        )

    # Include API router
    app.include_router(api_router, prefix="/api")

    @app.on_event("startup")
    def log_startup_diagnostics():
        diag = ocr_service.get_diagnostics(force_refresh=True)
        logger.info(f"OCR runtime diagnostics on startup: {diag}")

    @app.get("/", tags=["Root"])
    def root():
        return {
            "project": settings.PROJECT_NAME,
            "version": settings.VERSION,
            "docs": "/docs",
            "health": "/api/health"
        }

    return app

app = create_application()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.HOST, port=settings.PORT, reload=settings.DEBUG)
