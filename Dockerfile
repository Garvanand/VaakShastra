# ══════════════════════════════════════════════════════════════════
# VaakShastra — Multi-stage Dockerfile
# Target image size: < 800MB
# Includes: Python 3.11, ffmpeg (for audio processing)
# ══════════════════════════════════════════════════════════════════

# ── Stage 1: Builder ─────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ── Stage 2: Runtime ─────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# Non-root user for security
RUN groupadd -r vaakshastra && useradd -r -g vaakshastra -d /app -s /bin/bash vaakshastra

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libopus0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from builder
COPY --from=builder /install /usr/local

WORKDIR /app

# Copy application code
COPY vaakshastra/ vaakshastra/
COPY prompts/ prompts/
COPY tests/ tests/

# Create audio temp directory
RUN mkdir -p /tmp/vaakshastra_audio && chown -R vaakshastra:vaakshastra /tmp/vaakshastra_audio

# Switch to non-root user
USER vaakshastra

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Environment
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

EXPOSE 8000

# Run with uvicorn
CMD ["python", "-m", "uvicorn", "vaakshastra.server.webhook:app", \
     "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
