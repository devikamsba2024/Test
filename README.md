# WuChat RAG

A production-ready RAG (Retrieval-Augmented Generation) application for Wichita State University (WSU) that provides intelligent question-answering capabilities using official university documents. The system enables users to ask questions about academic programs and admissions, with answers generated from indexed university webpages and documents.

## About the Application

WuChat RAG is a secure, scalable document question-answering system designed specifically for Wichita State University. It combines semantic search with large language models to provide accurate, context-aware answers from official university documentation.

**Key Features:**
- 📄 **Document Processing**: Processes markdown documents from a configurable folder
- 🔍 **Semantic Search**: Uses advanced embedding models (BGE) for intelligent document retrieval
- 🤖 **LLM Integration**: Supports OpenRouter API and local vLLM servers
- 💬 **Multi-turn Conversations**: Persistent chat sessions with conversation history
- 🔒 **Security**: Implements input validation, prompt injection protection, and safe error handling
- 📊 **Dashboard UI**: Streamlit-based dashboard for index management and monitoring
- 🚀 **REST API**: FastAPI backend for frontend integration

## Technologies Used

### Backend
- **Python 3.11**: Core programming language
- **FastAPI**: REST API framework for backend services
- **Streamlit**: Dashboard UI framework
- **ChromaDB**: Vector database for document embeddings storage
- **Sentence Transformers**: BGE (BAAI/bge-base-en-v1.5) embedding model for semantic search
- **PyTorch**: Deep learning framework for embeddings
- **SQLite**: Persistent storage for chat session history
- **Pydantic**: Data validation and settings management

### LLM Integration
- **OpenRouter API**: Cloud-based LLM provider (default: GPT-4o-mini)
- **vLLM**: Local LLM server support (OpenAI-compatible)

### Document Processing
- **pypdf**: PDF document parsing
- **Markdown**: Text processing and chunking

### Deployment
- **Docker**: Containerization
- **Docker Compose**: Multi-container orchestration
- **Uvicorn**: ASGI server for FastAPI

### Security & Utilities
- **python-dotenv**: Environment variable management
- **rank-bm25**: Keyword-based search (hybrid search)
- **scikit-learn**: Machine learning utilities

## API Endpoints

### Health & Status

#### `GET /`
**Description**: Root endpoint - service information  
**Response**: Service name, status, and version

#### `GET /health`
**Description**: Health check endpoint  
**Response**: `{"status": "healthy"}`

#### `GET /api/status`
**Description**: Detailed API status with GPU information and index statistics  
**Response**: Status object with GPU info, service details, and timeout information

### Question Answering

#### `POST /api/ask`
**Description**: Answer a question using RAG pipeline (frontend-compatible)  
**Request Body**:
```json
{
  "q": "What programs are offered?",
  "user_id": "user123",
  "session_id": "session456"
}
```
**Response**:
```json
{
  "answer": "WSU offers...",
  "sources": [...],
  "query": "What programs are offered?",
  "num_chunks_retrieved": 5,
  "user_id": "user123",
  "session_id": "session456"
}
```
**Features**: Supports multi-turn conversations with session management

#### `POST /api/answer`
**Description**: Answer a question (alternative endpoint)  
**Request Body**: `{"query": "Your question here"}`  
**Response**: Answer with sources and metadata

### Index Management

#### `GET /api/status`
**Description**: Get document index status and statistics  
**Response**: Index statistics including chunk count, document count, and status

#### `POST /api/refresh`
**Description**: Refresh the document index (incremental update)  
**Response**: Operation status (runs in background for large document sets)

#### `POST /api/rebuild`
**Description**: Rebuild the document index from scratch  
**Query Parameters**: `force` (bool) - Force rebuild even if index exists  
**Response**: Operation status

#### `GET /api/index-operation-status`
**Description**: Get status of ongoing index operations (rebuild/refresh)  
**Response**: Operation status including progress, elapsed time, and operation type

### Auto-Refresh

#### `GET /api/auto-refresh/status`
**Description**: Get current auto-refresh configuration  
**Response**: Auto-refresh enabled status and interval in seconds

#### `POST /api/auto-refresh/toggle`
**Description**: Enable or disable automatic index refresh  
**Query Parameters**: `enabled` (bool) - Enable/disable auto-refresh  
**Response**: New status confirmation

#### `POST /api/auto-refresh/interval`
**Description**: Set auto-refresh interval  
**Query Parameters**: `interval` (int) - Interval in seconds (10-3600)  
**Response**: New interval confirmation

### Chat History

#### `GET /api/chat/history`
**Description**: Retrieve chat history for a session  
**Query Parameters**:
- `session_id` (optional): Session identifier
- `user_id` (optional): User identifier
- `max_messages` (optional, default: 500): Maximum messages to return (1-1000)

**Response**:
```json
{
  "session_id": "abc123",
  "messages": [
    {"role": "user", "content": "What is WSU?"},
    {"role": "assistant", "content": "WSU is..."}
  ],
  "total_messages": 2,
  "created_at": 1234567890.0,
  "updated_at": 1234567890.0
}
```

#### `DELETE /api/chat/session`
**Description**: Create a new chat session (clears old session and returns new session ID)  
**Query Parameters**:
- `session_id` (optional): Old session ID to delete
- `user_id` (optional): User identifier for new session

**Response**:
```json
{
  "status": "success",
  "message": "New chat session created",
  "session_id": "xyz789"
}
```
**Note**: Frontend must update session_id with the returned value for subsequent requests

## Deployment

### Prerequisites
- Docker and Docker Compose installed
- `.env` file configured (see `env.example`)

### Docker Deployment

1. **Configure Environment Variables**
   ```bash
   cp env.example .env
   # Edit .env and set required variables:
   # - OPENROUTER_API_KEY (required for OpenRouter)
   # - WUCHAT_DOCS_ROOT (document folder path)
   # - Other optional configurations
   ```

2. **Build and Start Services**
   ```bash
   docker compose build
   docker compose up -d
   ```

3. **Verify Deployment**
   - FastAPI API: http://localhost:8501
   - Streamlit Dashboard: http://localhost:8502
   - API Documentation: http://localhost:8501/docs

4. **View Logs**
   ```bash
   docker logs wuchat-rag -f
   ```

5. **Stop Services**
   ```bash
   docker compose down
   ```

### Docker Compose Configuration

The application runs two services in a single container:
- **FastAPI** (port 8501): REST API backend
- **Streamlit** (port 8502): Dashboard UI

### Volumes

The following volumes are mounted:
- **Documents**: `DOCS_HOST_PATH:/app/data` (read-only)
- **ChromaDB**: `chroma_db_data:/app/chroma_db` (persistent)
- **Chat History**: `chat_history_db:/app` (persistent SQLite database)
- **Hugging Face Cache**: `huggingface_cache:/root/.cache/huggingface` (model cache)

### Environment Variables

Key environment variables (see `env.example` for complete list):

**Required:**
- `OPENROUTER_API_KEY`: API key for OpenRouter (if using OpenRouter provider)

**Optional:**
- `WUCHAT_LLM_PROVIDER`: `openrouter` (default) or `vllm`
- `WUCHAT_DOCS_ROOT`: Document folder path (default: `/app/data`)
- `WUCHAT_CHAT_STORAGE_TYPE`: `sqlite` (default) or `memory`
- `WUCHAT_CHAT_DB_PATH`: Chat database path (default: `./chat_history.db`)
- `WUCHAT_EMBEDDING_MODEL`: Embedding model (default: `BAAI/bge-base-en-v1.5`)
- `WUCHAT_CHROMA_PERSIST_DIR`: ChromaDB directory (default: `./chroma_db`)

### Initial Setup

1. **Place Documents**: Add markdown (`.md`) files to the documents folder
2. **Access Dashboard**: Open http://localhost:8502
3. **Rebuild Index**: Click "🔨 Rebuild Index" in the sidebar
4. **Start Using**: Begin asking questions via API or integrate with frontend

### Production Considerations

- Set `WUCHAT_CHAT_STORAGE_TYPE=sqlite` for persistent chat history
- Configure proper CORS origins in `WUCHAT_CORS_ORIGINS`
- Use environment-specific document paths
- Monitor container health and logs
- Consider GPU support for faster embeddings (set `ENABLE_GPU=true` in `.env`)

## Architecture

```
wuchat_rag/
├── config.py              # Configuration management
├── security.py            # Input validation, prompt injection protection
├── ingest.py              # Document loading and chunking
├── vectorstore.py         # ChromaDB vector store and embeddings
├── llm_client.py          # LLM provider integration (OpenRouter/vLLM)
├── rag_pipeline.py         # End-to-end RAG logic
├── chat_history.py         # Chat session management (SQLite/memory)
├── api.py                 # Clean API functions
└── utils.py               # Shared utilities

api_server.py               # FastAPI REST API server
app_streamlit.py            # Streamlit dashboard UI
```

## Security Features

- ✅ Input validation and sanitization
- ✅ Prompt injection detection and mitigation
- ✅ Path traversal prevention
- ✅ Hardened system prompts
- ✅ Safe error handling
- ✅ Resource limits (query length, chunk size, timeouts)
- ✅ Secrets management via environment variables

## License

[Your License Here]
