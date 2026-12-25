# syntax=docker/dockerfile:1

FROM python:3.11-slim-bookworm

# Python + Streamlit runtime configuration
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    HOME=/home/app

# System libraries required by OpenCV (Haar Cascade), PyAV and PyTorch.
# curl is used only for the container healthcheck.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Run the app as a non-root user
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin app

WORKDIR /app

# Install Python dependencies first so this layer is cached between code changes
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Application code and the checkpoint used by app.py
COPY --chown=app:app app.py ./
COPY --chown=app:app src ./src
COPY --chown=app:app models/EfficientNetB0_lr0.0001_best.pth ./models/

USER app

EXPOSE 8501

# Many hosts inject PORT; default to 8501 for local / docker compose
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT:-8501}/_stcore/health" || exit 1

CMD ["sh", "-c", "exec streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true"]
