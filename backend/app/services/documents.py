import asyncio
import hashlib
import io
import json
import logging
import uuid
from pathlib import Path

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app import db
from app.config import settings
from app.llm import get_embeddings
from app.redis_client import get_redis
from app.services.data_ops import inspect_tables

logger = logging.getLogger(__name__)

TEXT_EXT = {".pdf", ".docx", ".txt", ".md"}
DATA_EXT = {".csv", ".xlsx"}

_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)


def _docs_key(session_id: str) -> str:
    return f"session:{session_id}:docs"


def resolve_path(stored: str) -> Path:
    """Data-file paths are stored relative to UPLOAD_DIR (older rows may hold absolute paths)."""
    p = Path(stored)
    if p.is_absolute():
        return p
    base = Path(settings.upload_dir)
    full = base / p
    # Some stored paths already start with the upload folder; don't add it twice.
    if not full.exists() and p.exists() and p.resolve().is_relative_to(base.resolve()):
        return p
    return full


def _remove_data_file(meta: dict) -> None:
    stored = (meta or {}).get("path")
    if stored:
        resolve_path(stored).unlink(missing_ok=True)


def _extract_text(ext: str, content: bytes) -> str:
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        text = "\n\n".join((p.extract_text() or "") for p in reader.pages)
    elif ext == ".docx":
        import docx

        d = docx.Document(io.BytesIO(content))
        parts = [p.text for p in d.paragraphs]
        for t in d.tables:
            for row in t.rows:
                parts.append(" | ".join(c.text for c in row.cells))
        text = "\n".join(parts)
    else:
        text = content.decode("utf-8", errors="ignore")
    # PostgreSQL TEXT columns reject NUL bytes, and pypdf sometimes emits them.
    return text.replace("\x00", "")


def _public(row: dict) -> dict:
    meta = row["meta"] or {}
    if row["kind"] == "text":
        summary = {"chunks": meta.get("chunks", 0)}
    else:
        summary = {
            "tables": [
                {"name": t["name"], "rows": t["rows"], "columns": [c["name"] for c in t["columns"]]}
                for t in meta.get("tables", [])
            ]
        }
    created = row["created_at"]
    return {
        "id": str(row["id"]),
        "filename": row["filename"],
        "kind": row["kind"],
        "created_at": created.isoformat() if hasattr(created, "isoformat") else str(created),
        "summary": summary,
    }


async def _find_by_hash(session_id: str, digest: str) -> dict | None:
    async with db.pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT id, filename, kind, meta, created_at FROM documents "
                "WHERE session_id=%s AND meta->>'sha256'=%s LIMIT 1",
                (session_id, digest),
            )
            row = await cur.fetchone()
    return _public(row) if row else None


async def ingest_file(session_id: str, filename: str, content: bytes) -> dict:
    name = Path(filename).name
    ext = Path(name).suffix.lower()
    if ext not in TEXT_EXT | DATA_EXT:
        raise ValueError(f"Unsupported file type '{ext}'. Allowed: {sorted(TEXT_EXT | DATA_EXT)}")
    if not content:
        raise ValueError("The file is empty")
    if ext == ".csv" and b"\x00" in content[:65536]:
        raise ValueError("This is not a text CSV file (it contains binary data)")

    # The same file uploaded twice would give every result twice; return the existing document instead.
    digest = hashlib.sha256(content).hexdigest()
    existing = await _find_by_hash(session_id, digest)
    if existing:
        return existing

    doc_id = uuid.uuid4()

    if ext in TEXT_EXT:
        try:
            text = await asyncio.to_thread(_extract_text, ext, content)
        except Exception as exc:
            logger.warning("Text extraction failed for %s: %s", name, exc)
            raise ValueError(f"Could not read this {ext} file (corrupt or password-protected?)")
        chunks = [c for c in _splitter.split_text(text) if c.strip()]
        if not chunks:
            raise ValueError("No extractable text found (scanned PDFs need OCR)")

        emb = get_embeddings()
        vectors: list[list[float]] = []
        for i in range(0, len(chunks), 64):
            vectors += await emb.aembed_documents(chunks[i : i + 64])

        async with db.pool.connection() as conn:
            async with conn.transaction():
                await conn.execute(
                    "INSERT INTO documents (id, session_id, filename, kind, meta) VALUES (%s,%s,%s,'text',%s)",
                    (doc_id, session_id, name, Jsonb({"chunks": len(chunks), "sha256": digest})),
                )
                async with conn.cursor() as cur:
                    await cur.executemany(
                        "INSERT INTO chunks (document_id, session_id, chunk_index, content, embedding) "
                        "VALUES (%s,%s,%s,%s,%s)",
                        [(doc_id, session_id, i, c, np.array(v)) for i, (c, v) in enumerate(zip(chunks, vectors))],
                    )
    else:
        rel_path = f"{session_id}/{doc_id}{ext}"  # stored relative to UPLOAD_DIR
        path = Path(settings.upload_dir) / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        try:
            tables = await asyncio.to_thread(inspect_tables, str(path), name, ext)
        except Exception as exc:
            path.unlink(missing_ok=True)
            raise ValueError(f"Could not parse table file: {exc}")
        try:
            async with db.pool.connection() as conn:
                await conn.execute(
                    "INSERT INTO documents (id, session_id, filename, kind, meta) VALUES (%s,%s,%s,'data',%s)",
                    (doc_id, session_id, name, Jsonb({"path": rel_path, "tables": tables, "sha256": digest})),
                )
        except Exception:
            path.unlink(missing_ok=True)
            raise

    await get_redis().delete(_docs_key(session_id))
    docs = await list_documents(session_id)
    return next(d for d in docs if d["id"] == str(doc_id))


async def list_documents(session_id: str) -> list[dict]:
    r = get_redis()
    cached = await r.get(_docs_key(session_id))
    if cached:
        return json.loads(cached)

    async with db.pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT id, filename, kind, meta, created_at FROM documents "
                "WHERE session_id=%s ORDER BY created_at DESC",
                (session_id,),
            )
            rows = await cur.fetchall()

    docs = [_public(row) for row in rows]
    await r.set(_docs_key(session_id), json.dumps(docs), ex=settings.session_cache_ttl)
    return docs


async def get_data_files(session_id: str) -> list[dict]:
    """Internal: data files with their absolute on-disk path and full table metadata."""
    async with db.pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT id, filename, meta FROM documents WHERE session_id=%s AND kind='data'",
                (session_id,),
            )
            rows = await cur.fetchall()
    out = []
    for r in rows:
        meta = dict(r["meta"])
        meta["path"] = str(resolve_path(meta.get("path", "")))
        out.append({"id": str(r["id"]), "filename": r["filename"], **meta})
    return out


async def delete_document(session_id: str, doc_id: str) -> bool:
    try:
        uid = uuid.UUID(doc_id)
    except ValueError:
        return False
    async with db.pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "DELETE FROM documents WHERE id=%s AND session_id=%s RETURNING kind, meta",
                (uid, session_id),
            )
            row = await cur.fetchone()
    if not row:
        return False
    if row["kind"] == "data":
        _remove_data_file(row["meta"])
    await get_redis().delete(_docs_key(session_id))
    return True


async def cleanup_old_documents(days: int) -> int:
    """Delete documents (chunks cascade) and data files older than `days`. Returns how many were removed."""
    if days <= 0:
        return 0
    async with db.pool.connection() as conn:
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "DELETE FROM documents WHERE created_at < now() - make_interval(days => %s::int) "
                "RETURNING session_id, kind, meta",
                (days,),
            )
            rows = await cur.fetchall()
    for row in rows:
        if row["kind"] == "data":
            _remove_data_file(row["meta"])
    r = get_redis()
    for sid in {row["session_id"] for row in rows}:
        await r.delete(_docs_key(sid))
    return len(rows)