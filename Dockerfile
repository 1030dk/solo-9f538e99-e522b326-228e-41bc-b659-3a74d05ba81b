FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CALIBRATION_MP_START=spawn \
    CALIBRATION_REUSE_SEGMENT_LIMIT=4 \
    CALIBRATION_RECOMPUTE_POINT_LIMIT=64

WORKDIR /srv

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# Run as an unprivileged user; spawn-based workers only need /srv.
RUN useradd --create-home --uid 10001 drill && chown -R drill:drill /srv
USER drill

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
