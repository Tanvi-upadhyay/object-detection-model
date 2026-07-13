# Use a lightweight python 3.10 runtime
FROM python:3.10-slim

# Install system dependencies for OpenCV and MediaPipe (needed for image manipulation)
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only PyTorch first to save bandwidth and prevent download corruption
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install the remaining Python requirements
RUN pip install --no-cache-dir \
    pymongo \
    fastapi \
    uvicorn \
    opencv-python-headless \
    mediapipe==0.10.14 \
    ultralytics \
    faiss-cpu \
    pyyaml

# Pre-download and cache DINOv2 and YOLOv8 weights so the container is 100% offline-ready
RUN python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')" && \
    python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"

# Copy code files
COPY . .

# Expose FastAPI backend port
EXPOSE 8002

CMD ["python", "server.py"]
