#!/bin/bash
set -e

# Start Streamlit in the background
echo "[STARTUP] Starting Streamlit on port 8502..."
streamlit run app_streamlit.py \
    --server.port=8502 \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --logger.level=info \
    2>&1 &

STREAMLIT_PID=$!
echo "[STARTUP] Streamlit started with PID: $STREAMLIT_PID"

# Wait a moment for Streamlit to initialize
sleep 3

# Check if Streamlit is still running
if ! kill -0 $STREAMLIT_PID 2>/dev/null; then
    echo "[ERROR] Streamlit process died immediately!"
    exit 1
fi

echo "[STARTUP] Starting FastAPI on port 8501..."

# Start FastAPI in foreground (this will be the main process)
exec uvicorn api_server:app \
    --host 0.0.0.0 \
    --port 8501 \
    --timeout-keep-alive 75 \
    --timeout-graceful-shutdown 30 \
    --log-level $(echo ${WUCHAT_LOG_LEVEL:-info} | tr '[:upper:]' '[:lower:]')

