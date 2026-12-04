# syntax=docker/dockerfile:1
# Multi-stage build: React frontend → FastAPI backend serving static SPA

# ---------------------------------------------------------------------------
# Stage 1: build frontend
# ---------------------------------------------------------------------------
FROM node:20-bookworm-slim AS frontend-build

WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---------------------------------------------------------------------------
# Stage 2: Python runtime
# ---------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    DEBUG=false \
    # Repo-root layout inside the image (matches backend/app/config.py BASE_DIR)
    DATA_DIR=/app/data \
    HAZARD_LAYERS_CSV=/app/data/hazard_layers.csv \
    UPLOAD_DIR=/app/uploads \
    GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR \
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=.tif,.tiff,.vrt \
    GDAL_HTTP_MERGE_CONSECUTIVE_RANGES=YES \
    GDAL_HTTP_MULTIPLEX=YES \
    GDAL_CACHEMAX=512

# System libs for rasterio / geopandas / matplotlib
# poppler-utils: pdftotext, for read_document on an uploaded PDF (aei_reports.extract).
RUN apt-get update && apt-get install -y --no-install-recommends \
        gdal-bin \
        libgdal-dev \
        libgeos-dev \
        libproj-dev \
        curl \
        git \
        poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (better layer caching)
COPY backend/requirements.txt backend/requirements-lock.txt /app/backend/
# aei-models (the model table, shared with AGUI and the platforms) is a private GitHub repo:
# pip fetches it with git, using the `github_token` build secret (never a build argument,
# which would stay in the image's history). Build with GITHUB_TOKEN=$(gh auth token).
RUN --mount=type=secret,id=github_token,required=true \
    GIT_CONFIG_COUNT=1 \
    GIT_CONFIG_KEY_0="url.https://x-access-token:$(cat /run/secrets/github_token)@github.com/.insteadOf" \
    GIT_CONFIG_VALUE_0="https://github.com/" \
    pip install --no-cache-dir -r /app/backend/requirements.txt -c /app/backend/requirements-lock.txt

# Application code
COPY backend/ /app/backend/
# Hazard catalog CSV (rasters are mounted at runtime — not baked into the image)
COPY data/hazard_layers.csv /app/data/hazard_layers.csv
# The vulnerability curve library (curve_library.CURVES_DIR = DATA_DIR/vulnerability_curves:
# the 218 library curves, the house curves and their indexes; 1.2 MB, tracked). Without it
# search_curve_library and the damage-cost guides fail with "the curve library index is missing".
COPY data/vulnerability_curves /app/data/vulnerability_curves

# Frontend build → served by FastAPI from backend/static
COPY --from=frontend-build /frontend/dist /app/backend/static

RUN mkdir -p /app/uploads /app/data/rasters \
    && useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app

USER appuser

WORKDIR /app/backend
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT}/health" || exit 1

# Single worker required: uploads + analysis caches live in process memory
CMD ["sh", "-c", "uvicorn main:app --host ${HOST} --port ${PORT} --workers 1"]
