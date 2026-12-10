# syntax=docker/dockerfile:1

# Hadir in one image. The screens are built first. A slim Python image then serves
# them and the API from one origin. Build it from the repository root:
#
#   docker build -f backend/Dockerfile -t hadir .
#
# Nothing secret is copied in: see Dockerfile.dockerignore. Settings come from the
# environment when the container runs.

FROM node:26-slim AS screens
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.15-slim
ARG UV_VERSION=0.13.13
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy
RUN pip install --no-cache-dir "uv==${UV_VERSION}" \
    && useradd --create-home --uid 10001 hadir \
    && mkdir /data \
    && chown hadir:hadir /data

# The dependencies first, from the lock file, so a change to the code does not
# install them again.
WORKDIR /app/backend
COPY backend/pyproject.toml backend/uv.lock ./
RUN uv sync --frozen --no-install-project --no-cache

# The code keeps the layout of the repository: it finds the risk model at
# ../data/models, as it does in a checkout.
COPY backend/hadir/ ./hadir/
COPY data/models/ /app/data/models/
COPY --from=screens /build/frontend/dist/ /app/frontend/dist/

ENV PATH="/app/backend/.venv/bin:${PATH}" \
    PYTHONPATH=/app/backend \
    STATIC_DIR=/app/frontend/dist \
    HADIR_DB=/data/hadir.db

# The clinic is kept in /data, so it is still there when the container is replaced.
USER hadir
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD python -c "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2).status != 200)"

# One process and one worker: the event bus lives in the process, and SQLite has one writer.
CMD ["uvicorn", "hadir.api.main:create", "--factory", "--host", "0.0.0.0", "--port", "8000"]
