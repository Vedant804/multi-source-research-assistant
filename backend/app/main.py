import asyncio
import contextlib
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import db
from app.config import settings
from app.redis_client import close_redis, get_redis
from app.routers import documents, research
from app.services.documents import cleanup_old_documents

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

CLEANUP_INTERVAL_SECONDS = 6 * 3600


async def _cleanup_loop() -> None:
    """Periodically delete documents (and their files/chunks) older than DOC_RETENTION_DAYS."""
    while True:
        try:
            removed = await cleanup_old_documents(settings.doc_retention_days)
            if removed:
                logger.info("Cleanup removed %d expired document(s)", removed)
        except Exception:
            logger.exception("Document cleanup failed")
        await asyncio.sleep(CLEANUP_INTERVAL_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    await db.init_db()
    await get_redis().ping()
    cleanup_task = asyncio.create_task(_cleanup_loop()) if settings.doc_retention_days > 0 else None
    yield
    if cleanup_task:
        cleanup_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await cleanup_task
    await db.close_db()
    await close_redis()


docs = {} if settings.enable_docs else {"docs_url": None, "redoc_url": None, "openapi_url": None}
app = FastAPI(title="Multi-Source Research Assistant", version="1.0.0", lifespan=lifespan, **docs)

# No cookies are used (the session ID travels in a header), so credentials are not allowed.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-Session-Id"],
)


class BodySizeLimit:
    """Reject an upload request by its Content-Length before it is read (and spooled to disk).
    The per-file limit is still checked in the upload route; requests without a length pass here."""

    def __init__(self, app, max_bytes: int):
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["method"] == "POST" and scope["path"].startswith("/api/documents"):
            length = dict(scope["headers"]).get(b"content-length")
            if length and length.isdigit() and int(length) > self.max_bytes:
                response = JSONResponse(
                    {"detail": f"Upload too large (max {settings.max_upload_mb} MB per file, "
                               f"{settings.max_files_per_upload} files per upload)"},
                    status_code=413,
                )
                return await response(scope, receive, send)
        return await self.app(scope, receive, send)


app.add_middleware(
    BodySizeLimit,
    max_bytes=(settings.max_upload_mb * settings.max_files_per_upload + 1) * 1024 * 1024,
)

app.include_router(documents.router, prefix="/api/documents", tags=["documents"])
app.include_router(research.router, prefix="/api/research", tags=["research"])


@app.get("/api/health")
async def health():
    checks = {"redis": False, "postgres": False}
    try:
        checks["redis"] = bool(await get_redis().ping())
    except Exception:
        pass
    try:
        async with db.pool.connection() as conn:
            await conn.execute("SELECT 1")
        checks["postgres"] = True
    except Exception:
        pass
    return {"status": "ok" if all(checks.values()) else "degraded", **checks}