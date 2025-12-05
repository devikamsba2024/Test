#!/bin/bash
# Script to enable/disable GPU support in docker-compose.yml
# Usage: ./setup-gpu.sh enable  or  ./setup-gpu.sh disable

ENABLE_GPU=${1:-disable}

if [ "$ENABLE_GPU" = "enable" ]; then
    echo "Enabling GPU support in docker-compose.yml..."
    
    # Create override file for GPU
    cat > docker-compose.override.yml << 'EOF'
services:
  wuchat-rag:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
EOF
    
    echo "✓ GPU support enabled. Restart container with: docker compose up -d"
elif [ "$ENABLE_GPU" = "disable" ]; then
    echo "Disabling GPU support..."
    rm -f docker-compose.override.yml
    echo "✓ GPU support disabled. Restart container with: docker compose up -d"
else
    echo "Usage: $0 [enable|disable]"
    exit 1
fi

