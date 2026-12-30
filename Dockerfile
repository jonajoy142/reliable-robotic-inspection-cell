FROM python:3.11-slim-bookworm

# Software OpenGL for headless MuJoCo rendering; libgl1/libglib2.0-0 for OpenCV.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libosmesa6 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ENV MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa MPLBACKEND=Agg PYTHONUNBUFFERED=1

WORKDIR /app

# CPU-only PyTorch first, so the default CUDA wheels are not pulled in.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Dependencies in their own layer; the source is copied afterwards.
COPY pyproject.toml ./
RUN mkdir src && touch README.md && pip install --no-cache-dir -e .

COPY . .
RUN pip install --no-cache-dir --no-deps -e .

CMD ["python3", "-m", "unittest", "discover"]
