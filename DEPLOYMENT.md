# Deployment Guide - WuChat RAG

This guide covers deploying WuChat RAG to various platforms.

## Prerequisites

- Docker and Docker Compose (for containerized deployment)
- Or Python 3.10+ with pip (for direct deployment)
- OpenRouter API key (required)

## Quick Start (Docker Compose)

```bash
# 1. Clone the repo
git clone https://github.com/devikamsba2024/wuchat_v1_RAG.git
cd wuchat_v1_RAG

# 2. Copy env file and configure it
cp env.example .env
vi .env   # or your preferred editor; set OPENROUTER_API_KEY, DOCS_HOST_PATH, etc.

# 3. Prepare documents folder (outside repo)
mkdir -p ~/Documents/wuchat_docs
# Add your Markdown/PDF files to ~/Documents/wuchat_docs

# 4. (Optional) Update .env -> DOCS_HOST_PATH if you used a custom path

# 5. Build and start
docker compose up -d

# 6. Open the app
open http://localhost:8501   # or use your browser manually

# 7. Logs & shutdown
docker compose logs -f
docker compose down
```

## Deployment Options

### Option 1: Docker Compose (Recommended for Local/Server)

**Best for:** Local servers, VPS, or cloud VMs

1. **Clone and navigate to project:**
   ```bash
   git clone https://github.com/devikamsba2024/wuchat_v1_RAG.git
   cd wuchat_v1_RAG
   ```

2. **Create `.env` file:**
   ```bash
   cp env.example .env
   # Edit .env and add:
   # - OPENROUTER_API_KEY (required)
   # - DOCS_HOST_PATH (optional, default: ~/Documents/wuchat_docs)
   ```

3. **Prepare documents folder (outside project):**
   ```bash
   # Default location:
   mkdir -p ~/Documents/wuchat_docs
   # Add your PDF files to ~/Documents/wuchat_docs/
   
   # Or use custom location and set DOCS_HOST_PATH in .env:
   # Example: mkdir -p /path/to/your/documents
   # Then set: DOCS_HOST_PATH=/path/to/your/documents
   ```

4. **Build and run with Docker Compose:**
   ```bash
   docker-compose up -d
   ```

5. **Enable GPU support (optional, if you have NVIDIA GPU):**
   ```bash
   # Option 1: Use the setup script
   ./setup-gpu.sh enable
   docker compose up -d
   
   # Option 2: Manually create docker-compose.override.yml
   cp docker-compose.override.yml.example docker-compose.override.yml
   docker compose up -d
   ```
   
   **Note:** GPU support requires:
   - NVIDIA drivers installed on host
   - nvidia-docker2 installed: `sudo apt-get install nvidia-docker2`
   - Docker daemon restarted after installing nvidia-docker2

6. **Access the application:**
   - Open http://localhost:8501 in your browser

7. **View logs:**
   ```bash
   docker-compose logs -f
   ```

7. **Stop the application:**
   ```bash
   docker-compose down
   ```

**Note:** To use a custom documents folder outside the project, set `DOCS_HOST_PATH` in your `.env` file to the absolute path on your host machine. The folder will be mounted to `/app/data` inside the container.

### Option 2: Docker (Standalone)

**Best for:** Any Docker-compatible platform

1. **Build the image:**
   ```bash
   docker build -t wuchat-rag .
   ```

2. **Run the container:**
   ```bash
   docker run -d \
     --name wuchat-rag \
     -p 8501:8501 \
     -e OPENROUTER_API_KEY=your_api_key_here \
     -e WUCHAT_DOCS_ROOT=/app/data \
     -v /path/to/your/documents:/app/data:ro \
     -v wuchat_chroma_db:/app/chroma_db \
     wuchat-rag
   ```

3. **Access:** http://localhost:8501

### Option 3: Streamlit Cloud

**Best for:** Quick public deployment (free tier available)

1. **Push code to GitHub:**
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   git remote add origin your-repo-url
   git push -u origin main
   ```

2. **Go to [Streamlit Cloud](https://streamlit.io/cloud)**

3. **Click "New app"**

4. **Configure:**
   - Repository: Select your GitHub repo
   - Branch: `main`
   - Main file: `app_streamlit.py`

5. **Set secrets in Streamlit Cloud dashboard:**
   - `OPENROUTER_API_KEY`: Your OpenRouter API key
   - Optionally set other environment variables

6. **Note:** For Streamlit Cloud, you'll need to store documents differently:
   - Option A: Include small documents in the repo (under `data/`)
   - Option B: Use external storage (S3, Google Cloud Storage) and load via API
   - Option C: Mount external storage volumes (paid plans)

### Option 4: Cloud Platforms

#### AWS (EC2 + Docker)

1. **Launch EC2 instance** (Ubuntu 22.04, t3.medium or larger)
2. **Install Docker:**
   ```bash
   curl -fsSL https://get.docker.com -o get-docker.sh
   sudo sh get-docker.sh
   sudo usermod -aG docker ubuntu
   ```
3. **Clone repository and deploy** (same as Option 1)
4. **Configure security group** to allow port 8501
5. **Set up reverse proxy** (nginx) for HTTPS:
   ```nginx
   server {
       listen 80;
       server_name your-domain.com;
       
       location / {
           proxy_pass http://localhost:8501;
           proxy_http_version 1.1;
           proxy_set_header Upgrade $http_upgrade;
           proxy_set_header Connection "upgrade";
           proxy_set_header Host $host;
           proxy_set_header X-Real-IP $remote_addr;
       }
   }
   ```

#### Google Cloud Platform (Cloud Run)

1. **Build and push image:**
   ```bash
   gcloud builds submit --tag gcr.io/PROJECT-ID/wuchat-rag
   ```

2. **Deploy to Cloud Run:**
   ```bash
   gcloud run deploy wuchat-rag \
     --image gcr.io/PROJECT-ID/wuchat-rag \
     --platform managed \
     --region us-central1 \
     --allow-unauthenticated \
     --set-env-vars OPENROUTER_API_KEY=your_key \
     --set-env-vars WUCHAT_DOCS_ROOT=/app/data \
     --add-volume name=docs,type=cloud-storage,bucket=your-bucket \
     --update-volume-mounts volume=docs,mount-path=/app/data
   ```

#### Azure (Container Instances)

1. **Build and push to Azure Container Registry:**
   ```bash
   az acr build --registry your-registry --image wuchat-rag:latest .
   ```

2. **Deploy:**
   ```bash
   az container create \
     --resource-group your-rg \
     --name wuchat-rag \
     --image your-registry.azurecr.io/wuchat-rag:latest \
     --cpu 2 --memory 4 \
     --registry-login-server your-registry.azurecr.io \
     --environment-variables OPENROUTER_API_KEY=your_key \
     --ports 8501 \
     --dns-name-label wuchat-rag
   ```

### Option 5: Direct Python Deployment

**Best for:** Development or when you have full server control

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set environment variables:**
   ```bash
   export OPENROUTER_API_KEY=your_key
   export WUCHAT_DOCS_ROOT=/path/to/documents
   ```

3. **Run Streamlit:**
   ```bash
   streamlit run app_streamlit.py
   ```

4. **For production, use with gunicorn + nginx** or **systemd service**:
   ```ini
   # /etc/systemd/system/wuchat-rag.service
   [Unit]
   Description=WuChat RAG Streamlit App
   After=network.target

   [Service]
   Type=simple
   User=www-data
   WorkingDirectory=/path/to/wuchat_rag
   Environment="OPENROUTER_API_KEY=your_key"
   Environment="WUCHAT_DOCS_ROOT=/path/to/documents"
   ExecStart=/path/to/venv/bin/streamlit run app_streamlit.py --server.port=8501 --server.address=0.0.0.0
   Restart=always

   [Install]
   WantedBy=multi-user.target
   ```

## Security Considerations for Production

1. **HTTPS:** Always use HTTPS in production (use nginx/caddy reverse proxy)

2. **Authentication:** Add authentication layer:
   - Streamlit Cloud: Built-in authentication available
   - Self-hosted: Use nginx with basic auth or OAuth proxy

3. **Environment Variables:** Never commit `.env` file or expose API keys

4. **Rate Limiting:** Consider adding rate limiting for production use

5. **Firewall:** Restrict access to necessary ports only

6. **Updates:** Keep dependencies updated for security patches

## Troubleshooting

### Container won't start
- Check logs: `docker-compose logs`
- Verify environment variables are set
- Ensure documents folder is accessible

### Out of memory
- Increase container memory limit
- Use smaller embedding model
- Reduce `MAX_RETRIEVED_CHUNKS`

### Slow performance
- Use GPU for embeddings (`WUCHAT_EMBEDDING_DEVICE=cuda` if available)
- Increase container CPU/memory resources
- Optimize chunk size and overlap

### Documents not found
- Verify `WUCHAT_DOCS_ROOT` path is correct
- Check volume mounts in docker-compose.yml
- Ensure files are readable by container user

## Monitoring

For production deployments, consider:
- Application monitoring (e.g., Datadog, New Relic)
- Log aggregation (e.g., ELK stack, CloudWatch)
- Health check endpoints (already included in Dockerfile)
- Resource usage monitoring (CPU, memory, disk)

## Scaling

- **Horizontal scaling:** Run multiple instances behind load balancer
- **Vertical scaling:** Increase container resources
- **Vector store:** Consider external vector database (Pinecone, Weaviate) for shared state

