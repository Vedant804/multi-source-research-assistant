import re

from fastapi import Header, HTTPException, Request

# The frontend always sends a UUID. fullmatch (not match + "$") so a trailing newline is rejected.
_SESSION_RE = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")


async def get_session_id(x_session_id: str | None = Header(default=None)) -> str:
    if not x_session_id or not _SESSION_RE.fullmatch(x_session_id):
        raise HTTPException(status_code=400, detail="Missing or invalid X-Session-Id header")
    return x_session_id.lower()

def client_ip(request: Request) -> str:
    """The caller's address. Behind a reverse proxy this is the proxy's address unless uvicorn runs
    with --proxy-headers (and --forwarded-allow-ips set to the proxy), which makes it the real client."""
    return request.client.host if request.client else "unknown"
