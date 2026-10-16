FROM python:3.12-slim
# MediaPipe needs EGL/GLES at runtime even on CPU.
RUN apt-get update && apt-get install -y --no-install-recommends libegl1 libgles2 && rm -rf /var/lib/apt/lists/*
WORKDIR /app/backend
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/app ./app
COPY scripts /app/scripts
COPY evaluation /app/evaluation
RUN python /app/scripts/download_models.py && (python /app/scripts/download_sign_model.py || echo "sign model not installed")
ENV ASL_DATA_DIR=/data
VOLUME /data
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
