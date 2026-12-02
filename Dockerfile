FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_ENDPOINT=https://hf-mirror.com

# System libraries: curl for the healthcheck, libgomp1 for future ONNX-based
# extensions. The image itself no longer bundles OpenCV; image inputs require the
# external opencv-preprocessor package (see README §5.2).
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY app ./app
COPY data ./data
COPY scripts ./scripts
COPY ui ./ui

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir .

# To enable image parsing inside the container, add the component at build time:
#   COPY opencv-preprocessor /opt/opencv-preprocessor
#   RUN pip install --no-cache-dir /opt/opencv-preprocessor
# (and mount it into the build context, or install it as a separate service)

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
