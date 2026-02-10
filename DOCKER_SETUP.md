# Docker Setup and Troubleshooting

## Moving Docker Data Directory to Larger Partition

### Problem
Docker builds were failing with "no space left on device" error because the default Docker root directory was on a partition with limited space.

### Diagnosis
```bash
# Check disk usage
df -h

# Check Docker root directory
docker info | grep -E "Docker Root Dir|Storage Driver"
```

**Initial State:**
- Root partition (`/dev/sda3`): 251GB total, 234GB used, 5.8GB available (98% full)
- Data partition (`/dev/sdb1`): 1007GB total, 75GB used, 881GB available (8% full)
- Docker Root Dir: `/var/snap/docker/common/var-lib-docker` (on full partition)

### Solution: Move Docker to Larger Partition

Follow these steps to move Docker's data directory to a partition with more space:

#### Step 1: Stop Docker Service
```bash
sudo systemctl stop docker
sudo systemctl stop docker.socket
```

#### Step 2: Create New Docker Directory and Move Data
```bash
# Create new Docker directory on the larger disk
sudo mkdir -p /mnt/hdd1/docker

# Move existing Docker data (if any)
sudo rsync -aP /var/snap/docker/common/var-lib-docker/ /mnt/hdd1/docker/
```

#### Step 3: Configure Docker to Use New Location
```bash
# Create or edit Docker daemon configuration
sudo mkdir -p /var/snap/docker/current/config

# Create daemon.json with new data-root
sudo tee /var/snap/docker/current/config/daemon.json > /dev/null <<'EOF'
{
  "data-root": "/mnt/hdd1/docker"
}
EOF
```

#### Step 4: Restart Docker
```bash
sudo systemctl start docker
```

#### Step 5: Verify New Location
```bash
docker info | grep -E "Docker Root Dir|Storage Driver"
```

Expected output:
```
Storage Driver: overlay2
Docker Root Dir: /mnt/hdd1/docker
```

#### Step 6: Clean Up Old Docker Data
After verifying Docker is working with the new location:
```bash
sudo rm -rf /var/snap/docker/common/var-lib-docker/*
```

#### Step 7: Rebuild Docker Images
```bash
cd /mnt/hdd1/wuchat_v1_pipeline
docker-compose build
```

### Result
- Docker now has access to 881GB of free space
- Builds complete successfully without running out of disk space
- Root partition freed from Docker storage overhead

### Verification Commands
```bash
# Check Docker is running
sudo systemctl status docker

# Verify data directory location
docker info | grep "Docker Root Dir"

# Check available disk space
df -h /mnt/hdd1

# List Docker images and containers
docker images
docker ps -a
```

### Troubleshooting

#### If Docker fails to start after configuration change
```bash
# Check Docker logs
sudo journalctl -u docker.service -n 50 --no-pager

# Verify daemon.json syntax
cat /var/snap/docker/current/config/daemon.json

# Ensure directory permissions
sudo chown -R root:root /mnt/hdd1/docker
sudo chmod -R 755 /mnt/hdd1/docker
```

#### If builds still fail with space issues
```bash
# Clean up unused Docker resources
docker system prune -a

# Check Docker disk usage
docker system df

# Verify mount point has space
df -h /mnt/hdd1
```

### Notes for Snap-installed Docker
This guide is specifically for Docker installed via snap. The configuration path is:
- Config file: `/var/snap/docker/current/config/daemon.json`
- Default data dir: `/var/snap/docker/common/var-lib-docker`

For standard Docker installation, use:
- Config file: `/etc/docker/daemon.json`
- Default data dir: `/var/lib/docker`
