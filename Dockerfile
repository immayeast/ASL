# One container for hosting (Railway, Render, Fly, Hugging Face Spaces...): the API and the built web app on one port,
# with the trained sign model, fingerspelling reader and sign references from deploy/models baked in.
#   docker build -t asl-bridge . && docker run -p 8000:8000 -e WORKSHOP_TOKEN=... asl-bridge   ->  http://localhost:8000
# The platform's PORT is used when set. Put API keys in the platform's secrets, never in this file.
FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
# MediaPipe needs EGL/GLES at runtime even on CPU.
RUN apt-get update && apt-get install -y --no-install-recommends libegl1 libgles2 && rm -rf /var/lib/apt/lists/*
WORKDIR /app/backend
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY scripts/download_models.py /app/scripts/download_models.py
RUN python /app/scripts/download_models.py
COPY backend/app ./app
COPY evaluation /app/evaluation
COPY deploy/models/sign_model ./assets/sign_model
COPY deploy/models/fingerspell ./assets/fingerspell
COPY deploy/models/sign_refs ./sign_refs
COPY --from=web /web/dist ./static
COPY deploy/check_models.py /app/deploy/check_models.py
RUN ASL_REFS_DIR=/app/backend/sign_refs python /app/deploy/check_models.py
ENV ASL_DATA_DIR=/tmp/asl-data \
    ASL_REFS_DIR=/app/backend/sign_refs \
    ASL_STATIC_DIR=/app/backend/static \
    ASL_HOSTED=true \
    PORT=8000
EXPOSE 8000
# one worker: live calls share the process's MediaPipe slots and model caches
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
