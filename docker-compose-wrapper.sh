#!/bin/bash
# Wrapper script to conditionally enable GPU support based on ENABLE_GPU in .env
# This is the standard way to use docker compose - it reads ENABLE_GPU from .env
# Usage: ./docker-compose-wrapper.sh up -d
#        ./docker-compose-wrapper.sh logs -f
#        etc. (same as docker compose commands)

set -e

# Load .env file if it exists
if [ -f .env ]; then
    # Export variables, handling comments and empty lines
    export $(grep -v '^#' .env | grep -v '^$' | xargs)
fi

# Default to false if not set (GPU disabled by default)
ENABLE_GPU=${ENABLE_GPU:-false}

# Convert to lowercase for comparison
ENABLE_GPU=$(echo "$ENABLE_GPU" | tr '[:upper:]' '[:lower:]')

# Build docker-compose command
COMPOSE_FILES="-f docker-compose.yml"

# Add GPU override if enabled
if [ "$ENABLE_GPU" = "true" ]; then
    echo "✓ GPU support enabled (ENABLE_GPU=true)"
    COMPOSE_FILES="$COMPOSE_FILES -f docker-compose.gpu.yml"
else
    echo "ℹ GPU support disabled (ENABLE_GPU=false or not set)"
fi

# Pass all arguments to docker compose
exec docker compose $COMPOSE_FILES "$@"

