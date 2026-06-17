# CUDA runtime base with Python; pair with NVIDIA Container Toolkit on the host.
FROM pytorch/pytorch:2.2.2-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/hf \
    CONTROLNET_PATH=checkpoints/controlnet-final \
    BASE_MODEL=runwayml/stable-diffusion-v1-5

# OpenCV runtime deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install python deps first for layer caching (torch already in base image).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# App code + trained weights.
COPY src/ ./src/
COPY api/ ./api/
COPY checkpoints/ ./checkpoints/

EXPOSE 8000
# Single worker: one model copy per GPU. Scale with replicas, not workers.
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
