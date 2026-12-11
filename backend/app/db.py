import logging

import psycopg
from psycopg_pool import AsyncConnectionPool
from pgvector.psycopg import register_vector_async

from app.config import settings

logger = logging.getLogger(__name__)

pool: AsyncConnectionPool | None = None

# NOTE: there is intentionally no HNSW/IVFFlat index on chunks.embedding.
# Every query filters by session_id first (idx_chunks_session), so each search scans only one
# session's chunks (hundreds, not millions). An approximate index would be applied BEFORE the
# session filter and could return too few (or zero) rows for a session.
SCHEMA_STATEMENTS = [
    "CREATE EXTENSION IF NOT EXISTS vector",
    """
    CREATE TABLE IF NOT EXISTS documents (
        id UUID PRIMARY KEY,
        session_id TEXT NOT NULL,
        filename TEXT NOT NULL,
        kind TEXT NOT NULL CHECK (kind IN ('text','data')),
        meta JSONB NOT NULL DEFAULT '{}',
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_documents_session ON documents(session_id)",
    "CREATE INDEX IF NOT EXISTS idx_documents_created ON documents(created_at)",
    f"""
    CREATE TABLE IF NOT EXISTS chunks (
        id BIGSERIAL PRIMARY KEY,
        document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        session_id TEXT NOT NULL,
        chunk_index INT NOT NULL,
        content TEXT NOT NULL,
        embedding vector({settings.embedding_dim})
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_chunks_session ON chunks(session_id)",
    # Remove the index created by older versions of this project (see note above).
    "DROP INDEX IF EXISTS idx_chunks_embedding",
]


async def _configure(conn: psycopg.AsyncConnection) -> None:
    await register_vector_async(conn)


async def init_db() -> None:
    global pool
    # The extension must exist BEFORE pool connections register the vector type.
    async with await psycopg.AsyncConnection.connect(settings.database_url, autocommit=True) as conn:
        for stmt in SCHEMA_STATEMENTS:
            await conn.execute(stmt)

    pool = AsyncConnectionPool(
        settings.database_url,
        min_size=1,
        max_size=10,
        configure=_configure,
        check=AsyncConnectionPool.check_connection,  # replace stale connections transparently
        kwargs={"autocommit": True},
        open=False,
    )
    await pool.open()
    logger.info("PostgreSQL pool ready")


async def close_db() -> None:
    if pool is not None:
        await pool.close()