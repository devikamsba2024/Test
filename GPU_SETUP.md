# GPU Setup Guide for Reranker Model

## Problem
The reranker model is not detecting GPU in your VM/Docker container.

## Solution: Enable GPU Access in Docker

### Prerequisites
1. **NVIDIA GPU** installed in your VM
2. **NVIDIA drivers** installed on the host (check with `nvidia-smi`)
3. **nvidia-docker2** or **nvidia-container-toolkit** installed

### Step 1: Check GPU on Host

```bash
# Check if GPU is available on the host
nvidia-smi

# Should show your GPU information. If not, install NVIDIA drivers first.
```

### Step 2: Install nvidia-docker2 (if not installed)

**For Ubuntu/Debian:**
```bash
# Add NVIDIA package repositories
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list

# Install nvidia-docker2
sudo apt-get update
sudo apt-get install -y nvidia-docker2

# Restart Docker daemon
sudo systemctl restart docker
```

**For CentOS/RHEL:**
```bash
# Add NVIDIA package repositories
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.repo | sudo tee /etc/yum.repos.d/nvidia-docker.repo

# Install nvidia-docker2
sudo yum install -y nvidia-docker2

# Restart Docker daemon
sudo systemctl restart docker
```

### Step 3: Enable GPU in docker-compose.yml

Uncomment and configure the GPU section in `docker-compose.yml`:

**Option 1: Using deploy section (Docker Compose v3+, recommended)**
```yaml
services:
  wuchat-rag:
    # ... other config ...
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

**Option 2: Using runtime (older Docker versions)**
```yaml
services:
  wuchat-rag:
    # ... other config ...
    runtime: nvidia
    environment:
      - NVIDIA_VISIBLE_DEVICES=all
```

### Step 4: Rebuild and Restart

```bash
# Rebuild the container
docker compose build

# Restart with GPU support
docker compose down
docker compose up -d

# Check logs for GPU detection
docker compose logs wuchat-rag | grep -i "gpu\|cuda"
```

### Step 5: Verify GPU Detection

Check the logs for GPU detection messages:
```bash
docker compose logs wuchat-rag | grep -E "GPU detected|CUDA|device"
```

You should see:
```
✓ GPU detected - using CUDA for reranker
  GPU Count: 1
  Current Device: 0
  GPU Name: [Your GPU Name]
  GPU Memory: X.XX GB
```

### Alternative: Manual GPU Configuration

If auto-detection doesn't work, you can manually set the device:

In your `.env` file:
```bash
WUCHAT_RERANKER_DEVICE=cuda
```

### Troubleshooting

1. **"No GPU detected" in logs:**
   - Verify `nvidia-smi` works on the host
   - Check that `nvidia-docker2` is installed
   - Ensure Docker daemon was restarted after installing nvidia-docker2

2. **"CUDA not available" error:**
   - Check Docker has GPU access: `docker run --rm --gpus all nvidia/cuda:11.0-base nvidia-smi`
   - Verify NVIDIA drivers are compatible with your CUDA version

3. **Docker Compose GPU issues:**
   - Make sure you're using Docker Compose v1.28+ or Docker Compose v2
   - Try using `runtime: nvidia` instead of `deploy` section

4. **Check GPU in container:**
   ```bash
   docker compose exec wuchat-rag python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU count:', torch.cuda.device_count() if torch.cuda.is_available() else 0)"
   ```

### Testing GPU Detection

After setup, make a request to the API and check logs:
```bash
# Make a test request
curl -X POST http://localhost:8501/api/ask \
  -H "Content-Type: application/json" \
  -d '{"q": "test", "user_id": "test", "session_id": "test"}'

# Check logs for GPU usage
docker compose logs wuchat-rag | grep -i "reranker\|gpu\|cuda"
```

