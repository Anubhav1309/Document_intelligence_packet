# Two stages, for one reason: the model weights are ~450 MB and pip's build machinery is
# ~700 MB. Building in one image and copying only what runs keeps the final image roughly
# half the size of a single-stage build.
#
# The encoder is downloaded AT BUILD TIME into the image, not at first request. A container
# that reaches for the network on its first query is not reproducible, and in an air-gapped
# deployment it simply fails.

FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
COPY requirements.txt requirements-dev.txt ./

# CPU-only torch. The default wheel pulls ~2.5 GB of CUDA libraries that are dead weight on a
# CPU deployment, and this pipeline is designed to run on CPU.
RUN pip install --prefix=/install --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements-dev.txt

# Pre-download the shared encoder so the image is self-contained.
ENV HF_HOME=/install/hf
RUN HF_HUB_DISABLE_TELEMETRY=1 PYTHONPATH=/install/lib/python3.11/site-packages \
    python -c "\
from sentence_transformers import SentenceTransformer; \
SentenceTransformer('intfloat/multilingual-e5-small')"


FROM python:3.11-slim

# tesseract is a SYSTEM binary, not a Python package. `eng` and `nld` are installed: English
# for the target document mix, Dutch because the development corpus (OpenPSS) is Dutch.
# libgomp1 is LightGBM's OpenMP runtime.
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-eng tesseract-ocr-nld libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /install /usr/local
ENV HF_HOME=/usr/local/hf \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4 \
    DPI_WORKSPACE=/data/workspace \
    DPI_MODEL_DIR=/app/artifacts/stage1

WORKDIR /app
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY pyproject.toml README.md ./
# The trained model artifacts, if they exist. `.dockerignore` excludes the workspace and cache
# subdirectories, so this copies only the small model files. Copying `artifacts/stage1/`
# directly would fail the build on a checkout where training has not been run -- and the
# pipeline is designed to work without it, falling back to the rule cascade.
COPY artifacts/ ./artifacts/

# The workspace is a volume: stage outputs and the index are data, not part of the image.
RUN mkdir -p /data/workspace
VOLUME ["/data"]

# Fails the build if the pipeline cannot import or the encoder is missing from the image.
RUN python -c "\
from dpi.pipeline import DocumentIntelligence; \
from dpi.embed import get_encoder; \
e = get_encoder(allow_fallback=False); \
print('encoder ready:', e.name, e.dim)"

EXPOSE 8000
ENTRYPOINT ["python", "-m", "dpi.cli"]
CMD ["--help"]
