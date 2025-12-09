# WuChat RAG - Dockerfile
# Multi-stage build for efficient containerization

FROM python:3.11-slim as builder

# Set working directory
WORKDIR /app

# Configure HTTPS sources for Debian (fixes HTTP mirror access issues)
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources 2>/dev/null || \
    sed -i 's|http://.*.debian.org|https://deb.debian.org|g' /etc/apt/sources.list 2>/dev/null || true

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Production stage
FROM python:3.11-slim

WORKDIR /app

# Configure HTTPS sources for Debian (fixes HTTP mirror access issues)
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources 2>/dev/null || \
    sed -i 's|http://.*.debian.org|https://deb.debian.org|g' /etc/apt/sources.list 2>/dev/null || true

# Install runtime dependencies only
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy Python dependencies from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application code
COPY wuchat_rag/ ./wuchat_rag/
COPY app_streamlit.py .
COPY api_server.py .

# Create directories for data and vector store
RUN mkdir -p /app/data /app/chroma_db && \
    chmod 755 /app/data /app/chroma_db

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Expose ports
EXPOSE 8501 8502

# Health check (FastAPI endpoint)
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:8501/health || exit 1

# Run both FastAPI and Streamlit services
# FastAPI on port 8501, Streamlit on port 8502
CMD ["sh", "-c", "streamlit run app_streamlit.py --server.port=8502 --server.address=0.0.0.0 --server.headless=true & uvicorn api_server:app --host 0.0.0.0 --port 8501 --timeout-keep-alive 75 --timeout-graceful-shutdown 30 --log-level $(echo ${WUCHAT_LOG_LEVEL:-info} | tr '[:upper:]' '[:lower:]')"]



