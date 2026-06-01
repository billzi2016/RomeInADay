FROM python:3.11-slim

WORKDIR /app

# System deps for OpenCV and FAISS
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install core dependencies
COPY pyproject.toml .
RUN pip install --no-cache-dir \
    faiss-cpu \
    opencv-python-headless \
    numpy \
    tqdm \
    matplotlib \
    requests

# Copy source
COPY scripts/ scripts/
COPY nerf/     nerf/
COPY 3dgs/     3dgs/

# Rome16K dataset must be mounted at runtime:
#   docker run -v /path/to/Rome16K:/app/Rome16K -v /path/to/results:/app/results rome-in-a-day
# MPS (Apple Silicon) is not available inside Docker; CPU is used instead.
# For GPU acceleration, use the CUDA variant below.

VOLUME ["/app/Rome16K", "/app/results"]

CMD ["python", "scripts/localize.py", "--out", "results/"]
