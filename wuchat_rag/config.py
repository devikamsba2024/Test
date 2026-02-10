"""Configuration management for WuChat RAG application.

Centralizes all settings including paths, model names, and security limits.
Secrets should be loaded from environment variables (see env.example).
"""

import os
from pathlib import Path
from typing import Optional
from dataclasses import dataclass

# Load .env file if available (optional)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # python-dotenv not installed, skip .env loading
    pass


@dataclass
class Settings:
    """Application settings with defaults and environment variable overrides."""
    
    # Document storage (default: ~/Documents/wuchat_docs - outside project)
    DOCS_ROOT: Path = Path.home() / "Documents" / "wuchat_docs"
    
    # Embedding configuration
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-base-en-v1.5"  # BGE model, 768 dimensions (upgraded from all-MiniLM-L6-v2)
    EMBEDDING_DEVICE: str = "cpu"  # "cpu" or "cuda"
    ENABLE_PARALLEL_EMBEDDING: bool = True  # Enable parallel batch processing for faster embedding
    EMBEDDING_PARALLEL_WORKERS: int = 2  # Number of parallel workers for batch processing (reduced to 2 to prevent OOM)
    ENABLE_ASYNC_EMBEDDING: bool = False  # Enable async embedding (for web servers, non-blocking)
    
    # Embedding prefixes (for instruction-tuned models like BGE)
    # BGE models benefit from instruction prefixes to distinguish queries from documents
    EMBEDDING_QUERY_PREFIX: str = "Represent this sentence for searching relevant passages: "  # For queries
    EMBEDDING_CONTENT_PREFIX: str = ""  # For documents (empty for BGE, some models use "Represent this sentence: ")
    
    # Reranker configuration
    RERANKER_MODEL_NAME: str = "BAAI/bge-reranker-v2-m3"  # State-of-the-art reranker
    RERANKER_DEVICE: str = "auto"  # "auto", "cpu", or "cuda" - auto detects GPU if available
    USE_RERANKER_MODEL: bool = False  # Use dedicated reranker model (disabled - using keyword boost instead)
    RERANKER_TOP_K: int = 50  # Rerank top K chunks with model (before final selection)
    
    # Chunking configuration
    CHUNK_SIZE: int = 1000  # Chunk size in characters (1000 for optimal balance)
    CHUNK_OVERLAP: int = 100  # Overlap between chunks (10% of chunk size)
    
    # Vector store configuration
    VECTORSTORE_TYPE: str = "qdrant"  # Changed from "chroma" to "qdrant"
    CHROMA_PERSIST_DIR: Path = Path("./chroma_db")  # Legacy, kept for backward compatibility

    # Qdrant configuration
    QDRANT_HOST: str = "qdrant"  # Docker service name (use "localhost" for local development)
    QDRANT_PORT: int = 6333
    QDRANT_GRPC_PORT: int = 6334
    QDRANT_COLLECTION_NAME: str = "wuchat_docs"
    QDRANT_API_KEY: Optional[str] = None  # Optional API key for Qdrant Cloud

    # Scraper hash file for incremental sync
    # Path to JSON file containing URL hashes from scraper pipeline
    SCRAPER_HASH_FILE: Optional[Path] = None
    
    # LLM configuration
    LLM_PROVIDER: str = "openrouter"  # Supported: openrouter, vllm
    OPENROUTER_API_KEY: Optional[str] = None
    OPENROUTER_MODEL: str = "openai/gpt-oss-20b"  # GPT-OSS-20B model via OpenRouter
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    LOCAL_LLM_BASE_URL: str = "http://localhost:8000/v1"  # vLLM OpenAI-compatible server
    LOCAL_LLM_MODEL: str = "openai/gpt-oss-20b"  # GPT-OSS-20B model via vLLM
    LOCAL_LLM_API_KEY: Optional[str] = None  # Optional bearer for secured local endpoints
    LLM_TIMEOUT_SECONDS: int = 30
    LLM_TEMPERATURE: float = 0.1  # Lower for more deterministic RAG answers
    LLM_MAX_TOKENS: int = 500  # Reduced from 1000 to encourage concise responses
    
    # Retrieval configuration
    MAX_RETRIEVED_CHUNKS: int = 20  # Increased to capture more relevant chunks including program listings
    RETRIEVAL_SCORE_THRESHOLD: float = 0.0  # Filter chunks with combined_score < 0.0 before reranking (lowered to include more relevant chunks)
    USE_QUERY_EXPANSION: bool = False  # Disabled: Use queries as-is (no expansion)
    USE_HYBRID_SEARCH: bool = True  # Enable hybrid semantic + BM25 search
    USE_QUERY_REWRITING: bool = False  # Disabled: Use queries as-is (no rewriting)
    USE_RERANKING: bool = False  # Use reranking to improve result quality (disabled - reranker degrading results)
    
    # Security limits
    MAX_QUERY_LENGTH: int = 500  # Characters
    MAX_CHUNK_SIZE: int = 2000  # Characters (safety limit) - increased for better context in program listings
    MAX_PROMPT_LENGTH: int = 50000  # Maximum prompt length for LLM (prevent abuse)
    
    # Retry configuration
    LLM_MAX_RETRIES: int = 3  # Number of retries for LLM connection errors
    LLM_RETRY_DELAY_INITIAL: int = 1  # Initial retry delay in seconds (exponential backoff)
    
    # Hybrid search configuration
    # Note: With native Qdrant sparse vectors, RRF fusion handles ranking automatically
    # These weights are kept for backward compatibility but unused with native hybrid search
    HYBRID_SEARCH_SEMANTIC_WEIGHT: float = 0.7  # 70% semantic similarity (legacy)
    HYBRID_SEARCH_BM25_WEIGHT: float = 0.3  # 30% BM25 keyword matching (legacy)

    # Sparse vector model for hybrid search (used by FastEmbed)
    SPARSE_MODEL_NAME: str = "Qdrant/bm25"  # Native BM25 tokenizer, fast and efficient
    
    # Context formatting
    CONTEXT_SEPARATOR: str = "\n\n---\n\n"  # Separator between chunks in context
    
    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Auto-refresh configuration
    AUTO_REFRESH_ENABLED: bool = False  # Enable automatic document change detection (disabled by default to prevent concurrent rebuilds)
    AUTO_REFRESH_INTERVAL_SECONDS: int = 30  # Check for changes every 30 seconds
    
    # Chat history storage configuration
    CHAT_STORAGE_TYPE: str = "sqlite"  # "memory" or "sqlite" - use "sqlite" for persistent storage
    CHAT_DB_PATH: Path = Path("./chat_history.db")  # SQLite database path for chat sessions
    CHAT_MAX_CONVERSATIONS: int = 10000  # Maximum number of conversations to keep in database
    CHAT_MAX_MESSAGES_PER_CONVERSATION: int = 500  # Maximum messages per conversation before cleanup

    # Redis cache configuration
    CACHE_ENABLED: bool = True  # Enable query-answer caching
    REDIS_HOST: str = "localhost"  # Redis server hostname (use "redis" for Docker)
    REDIS_PORT: int = 6379  # Redis server port
    REDIS_PASSWORD: Optional[str] = None  # Redis password (optional)
    REDIS_CACHE_TTL_HOURS: int = 24  # Cache entry time-to-live in hours
    CACHE_SIMILARITY_THRESHOLD: float = 0.85  # Minimum cosine similarity for semantic cache match (0.0-1.0)
    
    # Batch processing configuration (for memory efficiency)
    # Increased defaults for 8GB RAM systems
    CHUNK_BATCH_SIZE: int = 200  # Number of chunks to process in each batch during indexing (increased from 100)
    EMBEDDING_BATCH_SIZE: int = 64  # Number of texts to embed in each batch (reduced to 64 to prevent OOM)
    REFRESH_CHUNK_BATCH_SIZE: int = 100  # Smaller batches for incremental refresh (increased from 50)
    REFRESH_EMBEDDING_BATCH_SIZE: int = 32  # Smaller embedding batches for incremental refresh (increased from 16)
    
    # Streamlit UI
    STREAMLIT_HOST: str = "localhost"
    STREAMLIT_PORT: int = 8501
    
    def __post_init__(self) -> None:
        """Load overrides from environment variables."""
        # Document root
        if docs_root := os.getenv("WUCHAT_DOCS_ROOT"):
            self.DOCS_ROOT = Path(docs_root)
        
        # Embedding model
        if model := os.getenv("WUCHAT_EMBEDDING_MODEL"):
            self.EMBEDDING_MODEL_NAME = model
        if device := os.getenv("WUCHAT_EMBEDDING_DEVICE"):
            self.EMBEDDING_DEVICE = device
        if parallel := os.getenv("WUCHAT_ENABLE_PARALLEL_EMBEDDING"):
            self.ENABLE_PARALLEL_EMBEDDING = parallel.lower() in ("true", "1", "yes")
        if workers := os.getenv("WUCHAT_EMBEDDING_PARALLEL_WORKERS"):
            self.EMBEDDING_PARALLEL_WORKERS = int(workers)
        if async_emb := os.getenv("WUCHAT_ENABLE_ASYNC_EMBEDDING"):
            self.ENABLE_ASYNC_EMBEDDING = async_emb.lower() in ("true", "1", "yes")
        # Embedding prefixes (for instruction-tuned models like BGE)
        if query_prefix := os.getenv("WUCHAT_EMBEDDING_QUERY_PREFIX"):
            self.EMBEDDING_QUERY_PREFIX = query_prefix
        if content_prefix := os.getenv("WUCHAT_EMBEDDING_CONTENT_PREFIX"):
            self.EMBEDDING_CONTENT_PREFIX = content_prefix
        
        # Chunking
        if chunk_size := os.getenv("WUCHAT_CHUNK_SIZE"):
            self.CHUNK_SIZE = int(chunk_size)
        if overlap := os.getenv("WUCHAT_CHUNK_OVERLAP"):
            self.CHUNK_OVERLAP = int(overlap)
        
        # Vector store
        if vectorstore_type := os.getenv("WUCHAT_VECTORSTORE_TYPE"):
            self.VECTORSTORE_TYPE = vectorstore_type.lower()
        if persist_dir := os.getenv("WUCHAT_CHROMA_PERSIST_DIR"):
            self.CHROMA_PERSIST_DIR = Path(persist_dir)

        # Qdrant configuration
        if qdrant_host := os.getenv("WUCHAT_QDRANT_HOST"):
            self.QDRANT_HOST = qdrant_host
        if qdrant_port := os.getenv("WUCHAT_QDRANT_PORT"):
            self.QDRANT_PORT = int(qdrant_port)
        if qdrant_grpc_port := os.getenv("WUCHAT_QDRANT_GRPC_PORT"):
            self.QDRANT_GRPC_PORT = int(qdrant_grpc_port)
        if qdrant_collection := os.getenv("WUCHAT_QDRANT_COLLECTION_NAME"):
            self.QDRANT_COLLECTION_NAME = qdrant_collection
        if qdrant_api_key := os.getenv("WUCHAT_QDRANT_API_KEY"):
            self.QDRANT_API_KEY = qdrant_api_key

        # Scraper hash file for incremental sync
        if hash_file := os.getenv("WUCHAT_SCRAPER_HASH_FILE"):
            self.SCRAPER_HASH_FILE = Path(hash_file)
        
        # OpenRouter
        if provider := os.getenv("WUCHAT_LLM_PROVIDER"):
            self.LLM_PROVIDER = provider.lower()
        if api_key := os.getenv("OPENROUTER_API_KEY"):
            self.OPENROUTER_API_KEY = api_key
        if model := os.getenv("OPENROUTER_MODEL"):
            self.OPENROUTER_MODEL = model
        if base_url := os.getenv("OPENROUTER_BASE_URL"):
            self.OPENROUTER_BASE_URL = base_url
        if local_base := os.getenv("LOCAL_LLM_BASE_URL"):
            self.LOCAL_LLM_BASE_URL = local_base
        if local_model := os.getenv("LOCAL_LLM_MODEL"):
            self.LOCAL_LLM_MODEL = local_model
        if local_api_key := os.getenv("LOCAL_LLM_API_KEY"):
            self.LOCAL_LLM_API_KEY = local_api_key
        
        # LLM parameters
        if timeout := os.getenv("WUCHAT_LLM_TIMEOUT"):
            self.LLM_TIMEOUT_SECONDS = int(timeout)
        if temp := os.getenv("WUCHAT_LLM_TEMPERATURE"):
            self.LLM_TEMPERATURE = float(temp)
        if max_tokens := os.getenv("WUCHAT_LLM_MAX_TOKENS"):
            self.LLM_MAX_TOKENS = int(max_tokens)
        
        # Retrieval
        if max_chunks := os.getenv("WUCHAT_MAX_CHUNKS"):
            self.MAX_RETRIEVED_CHUNKS = int(max_chunks)
        if threshold := os.getenv("WUCHAT_SCORE_THRESHOLD"):
            self.RETRIEVAL_SCORE_THRESHOLD = float(threshold)
        if use_expansion := os.getenv("WUCHAT_USE_QUERY_EXPANSION"):
            self.USE_QUERY_EXPANSION = use_expansion.lower() in ("true", "1", "yes")
        if use_rewriting := os.getenv("WUCHAT_USE_QUERY_REWRITING"):
            self.USE_QUERY_REWRITING = use_rewriting.lower() in ("true", "1", "yes")
        if use_reranking := os.getenv("WUCHAT_USE_RERANKING"):
            self.USE_RERANKING = use_reranking.lower() in ("true", "1", "yes")
        
        # Reranker model
        if reranker_model := os.getenv("WUCHAT_RERANKER_MODEL"):
            self.RERANKER_MODEL_NAME = reranker_model
        if reranker_device := os.getenv("WUCHAT_RERANKER_DEVICE"):
            self.RERANKER_DEVICE = reranker_device
        if use_reranker_model := os.getenv("WUCHAT_USE_RERANKER_MODEL"):
            self.USE_RERANKER_MODEL = use_reranker_model.lower() in ("true", "1", "yes")
        if reranker_top_k := os.getenv("WUCHAT_RERANKER_TOP_K"):
            self.RERANKER_TOP_K = int(reranker_top_k)
        
        # Security
        if max_query_len := os.getenv("WUCHAT_MAX_QUERY_LEN"):
            self.MAX_QUERY_LENGTH = int(max_query_len)
        
        # Logging
        if log_level := os.getenv("WUCHAT_LOG_LEVEL"):
            self.LOG_LEVEL = log_level
        
        # Auto-refresh
        if auto_refresh := os.getenv("WUCHAT_AUTO_REFRESH_ENABLED"):
            self.AUTO_REFRESH_ENABLED = auto_refresh.lower() in ("true", "1", "yes")
        if interval := os.getenv("WUCHAT_AUTO_REFRESH_INTERVAL"):
            try:
                self.AUTO_REFRESH_INTERVAL_SECONDS = int(interval)
            except ValueError:
                pass  # Keep default
        
        # Chat history storage
        if storage_type := os.getenv("WUCHAT_CHAT_STORAGE_TYPE"):
            self.CHAT_STORAGE_TYPE = storage_type.lower()
        if db_path := os.getenv("WUCHAT_CHAT_DB_PATH"):
            self.CHAT_DB_PATH = Path(db_path)
        if max_conv := os.getenv("WUCHAT_CHAT_MAX_CONVERSATIONS"):
            try:
                self.CHAT_MAX_CONVERSATIONS = int(max_conv)
            except ValueError:
                pass
        if max_msgs := os.getenv("WUCHAT_CHAT_MAX_MESSAGES_PER_CONVERSATION"):
            try:
                self.CHAT_MAX_MESSAGES_PER_CONVERSATION = int(max_msgs)
            except ValueError:
                pass

        # Redis cache configuration
        if cache_enabled := os.getenv("WUCHAT_CACHE_ENABLED"):
            self.CACHE_ENABLED = cache_enabled.lower() in ("true", "1", "yes")
        if redis_host := os.getenv("WUCHAT_REDIS_HOST"):
            self.REDIS_HOST = redis_host
        if redis_port := os.getenv("WUCHAT_REDIS_PORT"):
            try:
                self.REDIS_PORT = int(redis_port)
            except ValueError:
                pass
        if redis_password := os.getenv("WUCHAT_REDIS_PASSWORD"):
            self.REDIS_PASSWORD = redis_password
        if cache_ttl := os.getenv("WUCHAT_REDIS_CACHE_TTL_HOURS"):
            try:
                self.REDIS_CACHE_TTL_HOURS = int(cache_ttl)
            except ValueError:
                pass
        if similarity_threshold := os.getenv("WUCHAT_CACHE_SIMILARITY_THRESHOLD"):
            try:
                self.CACHE_SIMILARITY_THRESHOLD = float(similarity_threshold)
            except ValueError:
                pass

        # Chunking configuration
        if chunk_size := os.getenv("WUCHAT_CHUNK_SIZE"):
            self.CHUNK_SIZE = int(chunk_size)
        if chunk_overlap := os.getenv("WUCHAT_CHUNK_OVERLAP"):
            self.CHUNK_OVERLAP = int(chunk_overlap)
        
        # Batch processing
        if chunk_batch := os.getenv("WUCHAT_CHUNK_BATCH_SIZE"):
            self.CHUNK_BATCH_SIZE = int(chunk_batch)
        if emb_batch := os.getenv("WUCHAT_EMBEDDING_BATCH_SIZE"):
            self.EMBEDDING_BATCH_SIZE = int(emb_batch)
        if refresh_chunk_batch := os.getenv("WUCHAT_REFRESH_CHUNK_BATCH_SIZE"):
            self.REFRESH_CHUNK_BATCH_SIZE = int(refresh_chunk_batch)
        if refresh_emb_batch := os.getenv("WUCHAT_REFRESH_EMBEDDING_BATCH_SIZE"):
            self.REFRESH_EMBEDDING_BATCH_SIZE = int(refresh_emb_batch)
        
        # Streamlit
        if host := os.getenv("WUCHAT_STREAMLIT_HOST"):
            self.STREAMLIT_HOST = host
        if port := os.getenv("WUCHAT_STREAMLIT_PORT"):
            self.STREAMLIT_PORT = int(port)
        
        # Ensure directories exist or can be created (lazy - don't fail if parent doesn't exist yet)
        try:
            self.DOCS_ROOT.mkdir(parents=True, exist_ok=True)
        except (OSError, PermissionError):
            pass  # Will be validated when actually used
        
        try:
            self.CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
        except (OSError, PermissionError):
            pass  # Will be validated when actually used
        
        # Ensure chat DB directory exists
        try:
            self.CHAT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        except (OSError, PermissionError):
            pass  # Will be validated when actually used
    
    def validate(self) -> None:
        """Validate critical settings (call before using LLM client).
        
        Raises:
            ValueError: If required settings are missing
        """
        provider = self.LLM_PROVIDER.lower()
        
        if provider == "openrouter":
            if not self.OPENROUTER_API_KEY:
                raise ValueError(
                    "OPENROUTER_API_KEY environment variable is required when using the "
                    "OpenRouter provider. Please set it in your .env file or environment."
                )
        elif provider == "vllm":
            if not self.LOCAL_LLM_BASE_URL:
                raise ValueError(
                    "LOCAL_LLM_BASE_URL environment variable is required when using the "
                    "vLLM provider. Please set it in your .env file or environment."
                )
            if not self.LOCAL_LLM_MODEL:
                raise ValueError(
                    "LOCAL_LLM_MODEL environment variable is required when using the "
                    "vLLM provider. Please set it in your .env file or environment."
                )
        else:
            raise ValueError(
                f"Unsupported LLM_PROVIDER '{self.LLM_PROVIDER}'. "
                "Supported providers: openrouter, vllm"
            )


# Global settings instance
settings = Settings()

