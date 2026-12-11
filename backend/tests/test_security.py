"""Pre-deployment protections: upload limits, per-IP rate limits, CORS, request size, session isolation."""
import asyncio

import pytest
from fastapi.testclient import TestClient

from app import redis_client
from app.config import settings
from app.main import app
from app.routers import documents as documents_router
from app.routers import research as research_router
from app.services.documents import ingest_file

SID = "11111111-2222-4333-8444-555555555555"
H = {"X-Session-Id": SID}


@pytest.fixture
def client(monkeypatch):
    async def allow(key, limit, window_seconds=60):
        return True

    async def no_docs(session_id):
        return []

    monkeypatch.setattr(documents_router, "rate_limit_ok", allow)
    monkeypatch.setattr(research_router, "rate_limit_ok", allow)
    monkeypatch.setattr(documents_router, "list_documents", no_docs)
    return TestClient(app)  # not used as a context manager: no database or Redis needed


# ---------------- session header ----------------
@pytest.mark.parametrize("header", [None, "abc", "../../etc/passwd", SID + "\n"])
def test_invalid_session_ids_are_rejected(client, header):
    headers = {"X-Session-Id": header} if header is not None else {}
    assert client.get("/api/documents", headers=headers).status_code == 400


# ---------------- uploads ----------------
def test_too_many_files_in_one_upload(client):
    files = [("files", (f"f{i}.txt", b"hello", "text/plain")) for i in range(settings.max_files_per_upload + 1)]
    r = client.post("/api/documents", headers=H, files=files)
    assert r.status_code == 400 and "at most" in r.json()["detail"]


def test_session_document_limit(client, monkeypatch):
    async def full(session_id):
        return [{}] * settings.max_docs_per_session

    monkeypatch.setattr(documents_router, "list_documents", full)
    r = client.post("/api/documents", headers=H, files=[("files", ("a.txt", b"hello", "text/plain"))])
    assert r.status_code == 400 and "delete some" in r.json()["detail"]


def test_oversized_request_is_rejected_before_it_is_read(client):
    limit = (settings.max_upload_mb * settings.max_files_per_upload + 1) * 1024 * 1024
    r = client.post("/api/documents", headers={**H, "Content-Length": str(limit + 1)}, content=b"x")
    assert r.status_code == 413


def test_upload_rate_limit_per_ip(client, monkeypatch):
    async def deny_ip(key, limit, window_seconds=60):
        return not key.startswith("upload-ip:")

    monkeypatch.setattr(documents_router, "rate_limit_ok", deny_ip)
    r = client.post("/api/documents", headers=H, files=[("files", ("a.txt", b"hello", "text/plain"))])
    assert r.status_code == 429


@pytest.mark.parametrize("name", ["run.exe", "script.py", "page.html", "archive.zip"])
def test_unsupported_file_types_are_rejected(name):
    with pytest.raises(ValueError, match="Unsupported file type"):
        asyncio.run(ingest_file(SID, name, b"data"))


def test_binary_data_renamed_to_csv_is_rejected():
    with pytest.raises(ValueError, match="binary"):
        asyncio.run(ingest_file(SID, "evil.csv", b"MZ\x90\x00\x03\x00"))


# ---------------- research rate limits ----------------
def test_research_rate_limit_per_ip_even_with_new_session_ids(client, monkeypatch):
    async def deny_ip(key, limit, window_seconds=60):
        return not key.startswith("ip:")

    monkeypatch.setattr(research_router, "rate_limit_ok", deny_ip)
    r = client.post("/api/research/stream", headers=H, json={"query": "What is the EU AI Act?"})
    assert r.status_code == 429


def test_rate_limit_counts_per_key(monkeypatch):
    class FakeRedis:
        def __init__(self):
            self.counts = {}

        async def incr(self, key):
            self.counts[key] = self.counts.get(key, 0) + 1
            return self.counts[key]

        async def expire(self, key, seconds):
            pass

    fake = FakeRedis()
    monkeypatch.setattr(redis_client, "get_redis", lambda: fake)

    async def run():
        a = [await redis_client.rate_limit_ok("ip:1.2.3.4", 3) for _ in range(5)]
        b = await redis_client.rate_limit_ok("ip:5.6.7.8", 3)
        return a, b

    a, b = asyncio.run(run())
    assert a == [True, True, True, False, False] and b is True


# ---------------- CORS ----------------
def test_cors_rejects_unknown_origins(client):
    r = client.options("/api/documents", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in r.headers


def test_cors_allows_configured_origin_without_credentials(client):
    origin = settings.cors_origin_list[0]
    r = client.options("/api/documents", headers={
        "Origin": origin, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "x-session-id",
    })
    assert r.headers["access-control-allow-origin"] == origin
    assert "access-control-allow-credentials" not in r.headers
