FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# Run as an unprivileged user; it owns only the upload folder.
RUN useradd --create-home --uid 10001 appuser && mkdir -p /data/uploads && chown appuser /data/uploads
USER appuser

EXPOSE 8000
# --proxy-headers: behind a reverse proxy, use the real client IP (for the per-IP rate limits).
# FORWARDED_ALLOW_IPS should name the proxy's address; "*" is only safe when the API port is not public.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port 8000 --proxy-headers --forwarded-allow-ips \"${FORWARDED_ALLOW_IPS:-127.0.0.1}\""]