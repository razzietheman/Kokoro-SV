# Fixed Debian (glibc) base with Python 3.12. Required by kokoro 0.9.4 (Python <3.13)
# and by PyTorch manylinux CPU wheels. Supervisor 2026.04+ no longer passes BUILD_FROM.
FROM python:3.12-slim-bookworm

ARG BUILD_ARCH
ARG BUILD_VERSION

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/data/hf-cache \
    TORCH_HOME=/data/torch-cache

# libsndfile1 is needed by soundfile, libgomp1 by PyTorch CPU.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bash jq ca-certificates libsndfile1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch avoids pulling ~2 GB of CUDA libraries on HA OS.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        "torch==2.16.0+cpu"

# kokoro is installed without deps to avoid misaki/espeak-ng (kokoro-sv stubs misaki
# and uses its own neural Swedish G2P).
RUN pip install --no-cache-dir --no-deps "kokoro==0.9.4"

RUN pip install --no-cache-dir \
        "kokoro-sv==0.1.3" \
        "loguru" \
        "transformers>=4.44,<5" \
        "huggingface_hub" \
        "numpy<3" \
        "scipy" \
        "onnx" \
        "onnxruntime" \
        "attrs" \
        "soundfile" \
        "num2words" \
        "wyoming==1.12.0" \
        "flask==3.1.0" \
        "waitress==3.0.2"

COPY run.sh /run.sh
COPY app /app
RUN chmod +x /run.sh

ENV WYOMING_PORT=10200 \
    UI_PORT=8099 \
    MALLOC_ARENA_MAX=2 \
    MALLOC_TRIM_THRESHOLD_=131072 \
    ONEDNN_PRIMITIVE_CACHE_CAPACITY=64

EXPOSE 10200 8099
WORKDIR /data

ENTRYPOINT []
CMD ["/run.sh"]
