#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_ROOT="${ROOT_DIR}/.cache/model"

echo "==> Building and starting containers (LiveKit + backend)..."
docker compose -f "${ROOT_DIR}/docker-compose.yml" up -d --build

echo "==> Verifying GPU access inside Docker..."
docker run --rm --gpus all nvidia/cuda:12.2.0-runtime-ubuntu22.04 nvidia-smi >/dev/null
echo "==> GPU access ok."

echo "==> Downloading models inside the backend container (cached to .cache/model)..."
docker compose -f "${ROOT_DIR}/docker-compose.yml" run --rm \
  -e HF_HUB_ENABLE_HF_TRANSFER=1 \
  -e HF_HUB_DOWNLOAD_TIMEOUT=120 \
  backend python3 /app/scripts/download_models.py --root /app/.cache/model

echo "==> Backend is running at http://localhost:8000"
echo "==> Tailing backend logs (Ctrl+C to stop logs, containers keep running)"
docker compose -f "${ROOT_DIR}/docker-compose.yml" logs -f backend
