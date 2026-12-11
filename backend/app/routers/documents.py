import logging

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile

from app.config import settings
from app.deps import client_ip, get_session_id
from app.redis_client import rate_limit_ok
from app.schemas import DocumentOut
from app.services.documents import delete_document, ingest_file, list_documents

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("", response_model=list[DocumentOut])
async def get_documents(session_id: str = Depends(get_session_id)):
    return await list_documents(session_id)


@router.post("", response_model=list[DocumentOut])
async def upload_documents(
    request: Request,
    files: list[UploadFile] = File(...),
    session_id: str = Depends(get_session_id),
):
    # Uploads cost embedding calls and disk space, so they are limited per IP, per request and per session.
    if not await rate_limit_ok(f"upload-ip:{client_ip(request)}", settings.uploads_per_minute_per_ip):
        raise HTTPException(429, "Too many uploads. Please wait a minute and try again.")
    if len(files) > settings.max_files_per_upload:
        raise HTTPException(400, f"Upload at most {settings.max_files_per_upload} files at a time")
    existing = len(await list_documents(session_id))
    if existing + len(files) > settings.max_docs_per_session:
        raise HTTPException(
            400, f"A session can hold at most {settings.max_docs_per_session} files; delete some first"
        )
    created = []
    limit = settings.max_upload_mb * 1024 * 1024
    for f in files:
        content = await f.read(limit + 1)  # never load more than limit+1 bytes into memory
        if len(content) > limit:
            raise HTTPException(413, f"{f.filename} exceeds {settings.max_upload_mb} MB")
        try:
            created.append(await ingest_file(session_id, f.filename or "unnamed", content))
        except ValueError as exc:  # validation errors raised on purpose with user-safe messages
            raise HTTPException(400, f"{f.filename}: {exc}")
        except Exception:
            logger.exception("Ingestion failed for %s", f.filename)
            raise HTTPException(500, f"Failed to process {f.filename}. See the server logs for details.")
    return created


@router.delete("/{doc_id}")
async def remove_document(doc_id: str, session_id: str = Depends(get_session_id)):
    ok = await delete_document(session_id, doc_id)
    if not ok:
        raise HTTPException(404, "Document not found")
    return {"deleted": doc_id}