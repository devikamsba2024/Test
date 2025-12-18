#!/usr/bin/env python3
"""FastAPI backend server for WuChat RAG.

Provides REST API endpoints with CORS support for frontend integration.
Run with: uvicorn api_server:app --host 0.0.0.0 --port 8501 --reload
"""

import logging
import json
import os
from typing import Optional, List, Dict
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
from starlette.middleware.base import BaseHTTPMiddleware
import time

from wuchat_rag.api import (
    initialize_index,
    refresh_index,
    answer_question,
    get_index_status,
    get_index_operation_status
)
from wuchat_rag.config import settings

# Configure logging - respect config settings
# Read environment variable directly first to ensure we get it
env_log_level = os.getenv("WUCHAT_LOG_LEVEL", "INFO").upper()

from wuchat_rag.config import settings

# Use environment variable if set, otherwise use settings
# This ensures we get DEBUG if it's set in the environment
effective_log_level = env_log_level if env_log_level in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL") else settings.LOG_LEVEL.upper()

# Get log level from effective value
log_level = getattr(logging, effective_log_level, logging.INFO)

# Configure root logger (force=True to override any existing config)
logging.basicConfig(
    level=log_level,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    force=True  # Override any existing configuration
)

# Set log level for all existing loggers
logging.root.setLevel(log_level)
for logger_name in logging.root.manager.loggerDict:
    logging.getLogger(logger_name).setLevel(log_level)

logger = logging.getLogger(__name__)
logger.setLevel(log_level)


# Global flag for auto-refresh (can be toggled at runtime)
_auto_refresh_enabled = settings.AUTO_REFRESH_ENABLED
_auto_refresh_interval = settings.AUTO_REFRESH_INTERVAL_SECONDS

def get_auto_refresh_status() -> bool:
    """Get current auto-refresh status."""
    global _auto_refresh_enabled
    return _auto_refresh_enabled

def get_auto_refresh_interval() -> int:
    """Get current auto-refresh interval in seconds."""
    global _auto_refresh_interval
    return _auto_refresh_interval

def set_auto_refresh_status(enabled: bool) -> None:
    """Set auto-refresh status (takes effect immediately)."""
    global _auto_refresh_enabled
    _auto_refresh_enabled = enabled
    logger.info(f"Auto-refresh {'enabled' if enabled else 'disabled'}")

def set_auto_refresh_interval(interval_seconds: int) -> None:
    """Set auto-refresh interval (takes effect on next cycle)."""
    global _auto_refresh_interval
    if interval_seconds < 10:
        raise ValueError("Auto-refresh interval must be at least 10 seconds")
    if interval_seconds > 3600:
        raise ValueError("Auto-refresh interval cannot exceed 3600 seconds (1 hour)")
    _auto_refresh_interval = interval_seconds
    logger.info(f"Auto-refresh interval set to {interval_seconds} seconds")

async def auto_refresh_background_task():
    """Background task that periodically checks for document changes and auto-refreshes the index.
    
    Runs continuously, checking for changes at the configured interval.
    Non-blocking and handles errors gracefully.
    Checks the global _auto_refresh_enabled flag dynamically.
    """
    import asyncio
    
    logger.info("Auto-refresh background task started")
    
    while True:
        try:
            # Get current interval (can be changed dynamically)
            current_interval = get_auto_refresh_interval()
            # Wait for the configured interval
            await asyncio.sleep(current_interval)
            
            # Check if auto-refresh is enabled (check dynamically)
            if not get_auto_refresh_status():
                logger.debug("Auto-refresh is disabled, skipping check")
                continue
            
            # Check if documents have changed (lightweight check)
            try:
                # Import here to avoid circular dependency
                from wuchat_rag.api import refresh_index
                
                # Run refresh in thread pool to avoid blocking the async loop
                # refresh_index checks for changes internally and returns early if none
                import concurrent.futures
                loop = asyncio.get_event_loop()
                executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                
                def refresh_sync():
                    try:
                        result = refresh_index()
                        if "No changes detected" not in result.get("message", ""):
                            logger.info(f"Auto-refresh: {result.get('message', 'success')}")
                        else:
                            logger.debug("Auto-refresh: No document changes detected")
                    except Exception as e:
                        logger.error(f"Auto-refresh error: {e}", exc_info=True)
                
                # Run refresh in background (don't await to avoid blocking)
                loop.run_in_executor(executor, refresh_sync)
                    
            except Exception as e:
                logger.error(f"Error in auto-refresh task: {e}", exc_info=True)
                
        except asyncio.CancelledError:
            logger.info("Auto-refresh background task cancelled")
            break
        except Exception as e:
            logger.error(f"Unexpected error in auto-refresh task: {e}", exc_info=True)
            # Continue running even if there's an error
            await asyncio.sleep(settings.AUTO_REFRESH_INTERVAL_SECONDS)

# Also set level for common third-party loggers that might interfere
for logger_name in ["uvicorn", "uvicorn.access", "uvicorn.error", "fastapi", "httpcore", "httpx"]:
    logging.getLogger(logger_name).setLevel(log_level)

# Function to ensure log level is set (call this if logging gets reset)
def ensure_debug_logging() -> None:
    """Ensure DEBUG logging is enabled - call this if logs aren't showing DEBUG."""
    current_level = logging.root.level
    if current_level > logging.DEBUG:
        logging.root.setLevel(log_level)
        logger.setLevel(log_level)
        for logger_name in logging.root.manager.loggerDict:
            logging.getLogger(logger_name).setLevel(log_level)
        logger.warning(f"Log level was reset to {logging.getLevelName(current_level)}, re-applied {effective_log_level}")

# Log the configured log level for verification
logger.info(f"Logging configured with level: {effective_log_level} (Python: {logging.getLevelName(log_level)})")
logger.debug("=" * 60)
logger.debug("DEBUG logging is ENABLED - you should see this message if DEBUG is working")
logger.debug("=" * 60)
print(f"[STARTUP] ============================================================")
print(f"[STARTUP] Log level configuration:")
print(f"[STARTUP]   Environment variable WUCHAT_LOG_LEVEL: {os.getenv('WUCHAT_LOG_LEVEL', 'NOT SET')}")
print(f"[STARTUP]   Settings.LOG_LEVEL: {settings.LOG_LEVEL}")
print(f"[STARTUP]   Effective log level: {effective_log_level}")
print(f"[STARTUP]   Python log level: {logging.getLevelName(log_level)} (value: {log_level})")
print(f"[STARTUP]   Root logger level: {logging.getLevelName(logging.root.level)}")
print(f"[STARTUP]   API server logger level: {logging.getLevelName(logger.level)}")
print(f"[STARTUP] ============================================================")


class LoggingMiddleware(BaseHTTPMiddleware):
    """Middleware to log all HTTP requests and responses, and add keep-alive headers."""
    
    async def dispatch(self, request: Request, call_next):
        # Ensure DEBUG logging is still enabled
        ensure_debug_logging()
        
        start_time = time.time()
        
        # Log request (without consuming body)
        logger.info(f"Request: {request.method} {request.url.path}")
        logger.debug(f"[MIDDLEWARE] Request: {request.method} {request.url.path}")
        logger.debug(f"[MIDDLEWARE] Request headers: {dict(request.headers)}")
        logger.debug(f"[MIDDLEWARE] Query params: {dict(request.query_params)}")
        logger.debug(f"[MIDDLEWARE] Current log level: {logging.getLevelName(logger.level)}")
        
        # Process request
        try:
            response = await call_next(request)
            process_time = time.time() - start_time
            logger.info(f"Response: {response.status_code} - {process_time:.3f}s")
            
            # Add keep-alive headers to prevent connection timeouts
            response.headers["Connection"] = "keep-alive"
            response.headers["Keep-Alive"] = "timeout=75"
            
            return response
        except Exception as e:
            process_time = time.time() - start_time
            logger.error(f"Request failed after {process_time:.3f}s: {type(e).__name__}: {e}", exc_info=True)
            raise


# Initialize FastAPI app
app = FastAPI(
    title="WuChat RAG API",
    description="REST API for WuChat RAG question-answering system",
    version="1.0.0"
)

@app.on_event("startup")
async def startup_event():
    """Initialize application on startup - pre-load models and build index."""
    # Re-apply log level configuration after uvicorn starts
    ensure_debug_logging()
    
    # Force a DEBUG message to verify it works
    logger.debug("=" * 60)
    logger.debug("STARTUP: DEBUG logging verification - if you see this, DEBUG is working!")
    logger.debug("=" * 60)
    
    # Log current configuration
    logger.info(f"Startup: Log level is {logging.getLevelName(logging.root.level)} (value: {logging.root.level})")
    logger.debug(f"Startup: Environment WUCHAT_LOG_LEVEL={os.getenv('WUCHAT_LOG_LEVEL', 'NOT SET')}")
    logger.debug(f"Startup: Effective log level={effective_log_level}")
    
    # Pre-initialize models and index in background (non-blocking)
    # This allows the server to start serving requests while models load
    import asyncio
    import concurrent.futures
    
    def initialize_models_sync():
        """Initialize models synchronously (runs in thread pool)."""
        logger.info("=" * 60)
        logger.info("Pre-initializing models and index in background...")
        logger.info("=" * 60)
        
        try:
            # Pre-load embedding model and reranker model
            from wuchat_rag.api import get_rag_pipeline
            from wuchat_rag.reranker_model import is_reranker_available
            
            # Initialize vector store and embedding model (downloads embedding model if needed)
            # This also builds the index if documents exist
            logger.info("Loading embedding model and building index...")
            pipeline = get_rag_pipeline()  # This triggers initialization
            logger.info("✓ Embedding model loaded and index ready")
            
            # Pre-load reranker model if enabled (downloads if needed)
            # This happens in background, so server can serve requests
            if settings.USE_RERANKER_MODEL:
                logger.info("Pre-loading reranker model in background (this may take a few minutes on first download)...")
                try:
                    is_available = is_reranker_available()
                    if is_available:
                        logger.info("✓ Reranker model loaded and ready")
                    else:
                        logger.warning("Reranker model not available, will use algorithmic reranking")
                except Exception as e:
                    logger.warning(f"Could not pre-load reranker model: {e}. Will load on first use.")
            else:
                logger.info("Reranker model disabled, skipping pre-load")
            
            logger.info("=" * 60)
            logger.info("✓ Startup initialization complete - API is ready to serve requests")
            logger.info("=" * 60)
            
        except Exception as e:
            logger.error(f"Error during startup initialization: {e}", exc_info=True)
            logger.warning("Application will continue, but first request may be slow")
    
    # Start initialization in thread pool (non-blocking)
    loop = asyncio.get_event_loop()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    loop.run_in_executor(executor, initialize_models_sync)
    logger.info("Server starting - models loading in background. API will be available shortly.")
    
    # Always start background auto-refresh task (it checks the flag dynamically)
    asyncio.create_task(auto_refresh_background_task())
    if settings.AUTO_REFRESH_ENABLED:
        logger.info(f"Auto-refresh enabled: checking for document changes every {settings.AUTO_REFRESH_INTERVAL_SECONDS} seconds")
    else:
        logger.info("Auto-refresh disabled - use /api/refresh endpoint to manually refresh index")

# Add logging middleware
app.add_middleware(LoggingMiddleware)

# CORS configuration - allow requests from frontend
# For development: allow all origins (use specific origins in production)
# Set WUCHAT_CORS_ORIGINS env var to restrict origins (comma-separated)
cors_origins_env = os.getenv("WUCHAT_CORS_ORIGINS", "")
if cors_origins_env:
    # Use specific origins from environment variable
    allow_origins = [origin.strip() for origin in cors_origins_env.split(",")]
else:
    # Default: allow all origins for development (accessible from network)
    allow_origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=True,
    allow_methods=["*"],  # Allow all HTTP methods (GET, POST, etc.)
    allow_headers=["*"],  # Allow all headers
)


# Request/Response models
class AnswerRequest(BaseModel):
    """Request model for answer endpoint."""
    query: str


class AskRequest(BaseModel):
    """Request model for /api/ask endpoint (frontend format)."""
    q: str  # Query/question
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    context: Optional[dict] = None


class AnswerResponse(BaseModel):
    """Response model for answer endpoint."""
    answer: str
    sources: list
    query: str
    num_chunks_retrieved: int


class StatusResponse(BaseModel):
    """Response model for status endpoint."""
    status: str
    num_chunks: Optional[int] = None
    docs_root: Optional[str] = None
    error: Optional[str] = None


class IndexResponse(BaseModel):
    """Response model for index operations."""
    status: str
    message: str


class ChatHistoryResponse(BaseModel):
    """Response model for chat history endpoint."""
    session_id: str
    messages: List[Dict[str, str]]  # List of messages with 'role' and 'content'
    total_messages: int
    created_at: Optional[float] = None
    updated_at: Optional[float] = None


class ChatClearResponse(BaseModel):
    """Response model for clearing chat session."""
    status: str
    message: str
    session_id: str


# API Endpoints

@app.get("/")
async def root():
    """Health check endpoint."""
    return {
        "service": "WuChat RAG API",
        "status": "running",
        "version": "1.0.0"
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.get("/api/status")
async def api_status():
    """API status endpoint with detailed information."""
    # Check GPU availability
    gpu_info = {}
    try:
        import torch
        gpu_info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            gpu_info["gpu_count"] = torch.cuda.device_count()
            gpu_info["current_device"] = torch.cuda.current_device()
            gpu_info["gpu_name"] = torch.cuda.get_device_name(0)
            gpu_info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
        else:
            gpu_info["message"] = "No GPU detected. Check GPU_SETUP.md for configuration."
    except Exception as e:
        gpu_info["error"] = str(e)
    
    return {
        "status": "ready",
        "service": "WuChat RAG API",
        "version": "1.0.0",
        "timeout_info": {
            "keep_alive": "75 seconds",
            "max_request_time": "90 seconds",
            "note": "Requests may take 15-30 seconds to process"
        },
        "gpu": gpu_info
    }


@app.post("/api/ask")
async def ask_endpoint(request: AskRequest):
    """Answer a question using the RAG pipeline (frontend-compatible endpoint).
    
    This endpoint accepts the frontend's request format with 'q' field.
    Supports multi-turn conversations with session management.
    
    Args:
        request: AskRequest containing the query in 'q' field
        
    Returns:
        Response with answer, sources, and metadata in a format compatible with frontend
        
    Raises:
        HTTPException: If query is invalid or processing fails
    """
    # Ensure DEBUG logging is still enabled (in case something reset it)
    ensure_debug_logging()
    
    # Import conversation history manager
    from wuchat_rag.chat_history import get_chat_history_manager
    
    # Log incoming request for debugging
    logger.info(f"Received /api/ask request: query='{request.q[:100] if request.q else None}', "
                f"user_id={request.user_id}, session_id={request.session_id}")
    logger.debug(f"Full request details: q='{request.q}', user_id={request.user_id}, session_id={request.session_id}")
    
    try:
        # Extract query from 'q' field
        query = request.q
        if not query or not query.strip():
            error_msg = "Query cannot be empty"
            logger.warning(f"400 Bad Request: {error_msg}")
            raise HTTPException(status_code=400, detail=error_msg)
        
        logger.debug(f"Processing query: '{query[:200]}...'")
        
        # Get or create conversation session
        conversation_manager = get_chat_history_manager()
        session = conversation_manager.get_or_create_session(
            session_id=request.session_id,
            user_id=request.user_id
        )
        
        # Get conversation history BEFORE adding current message (to avoid including it twice)
        conversation_history = conversation_manager.get_conversation_history(
            session.session_id,
            max_turns=5
        )
        
        # Get conversation messages array (OpenWebUI style) - excludes current question
        conversation_messages = conversation_manager.get_messages_array(
            session.session_id,
            max_messages=10  # Last 10 messages (5 turns = 10 messages)
        )
        
        # Debug logging - FORCE output
        print(f"[API_SERVER DEBUG] conversation_messages: {conversation_messages}", flush=True)
        logger.info(f"[API_SERVER] conversation_messages retrieved: type={type(conversation_messages)}, len={len(conversation_messages) if conversation_messages else 0}")
        if conversation_messages:
            logger.info(f"[API_SERVER] Found {len(conversation_messages)} conversation messages")
            for i, msg in enumerate(conversation_messages, 1):
                logger.info(f"[API_SERVER]   Message {i}: {msg.get('role', 'unknown')} - {msg.get('content', '')[:60]}...")
        else:
            logger.info("[API_SERVER] conversation_messages is None or empty - NO CONVERSATION CONTEXT")
        
        # Add user message to conversation (after getting history)
        conversation_manager.add_message(session.session_id, "user", query)
        
        # Get answer from RAG pipeline with conversation history (OpenWebUI style)
        logger.info(f"[API_SERVER] Calling answer_question with conversation_messages={conversation_messages is not None}, len={len(conversation_messages) if conversation_messages else 0}")
        result = answer_question(
            query, 
            conversation_history=conversation_history,
            conversation_messages=conversation_messages
        )
        
        # Add assistant response to conversation
        conversation_manager.add_message(
            session.session_id,
            "assistant",
            result["answer"],
            sources=result["sources"]
        )
        
        logger.info(f"Successfully processed query, retrieved {result['num_chunks_retrieved']} chunks")
        
        # Return response in format expected by frontend
        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "query": result["query"],
            "num_chunks_retrieved": result["num_chunks_retrieved"],
            "user_id": request.user_id,
            "session_id": session.session_id  # Return session_id so frontend can use it
        }
    except ValueError as e:
        # Validation errors (e.g., empty query, too long, config issues)
        error_msg = str(e)
        logger.error(f"400 Bad Request (ValueError): {error_msg}", exc_info=True)
        raise HTTPException(status_code=400, detail=error_msg)
    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except Exception as e:
        # Unexpected errors
        logger.error(f"500 Internal Server Error in /api/ask: {type(e).__name__}: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Internal server error while processing question"
        )


@app.post("/api/answer", response_model=AnswerResponse)
async def answer_endpoint(request: AnswerRequest):
    """Answer a question using the RAG pipeline.
    
    Args:
        request: AnswerRequest containing the user query
        
    Returns:
        AnswerResponse with answer, sources, and metadata
        
    Raises:
        HTTPException: If query is invalid or processing fails
    """
    try:
        result = answer_question(request.query)
        return AnswerResponse(**result)
    except ValueError as e:
        # Validation errors (e.g., empty query, too long)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error in answer endpoint: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Internal server error while processing question"
        )


@app.get("/api/status", response_model=StatusResponse)
async def status_endpoint():
    """Get the current status of the document index.
    
    Returns:
        StatusResponse with index statistics
    """
    try:
        status = get_index_status()
        return StatusResponse(**status)
    except Exception as e:
        logger.error(f"Error in status endpoint: {e}", exc_info=True)
        return StatusResponse(
            status="error",
            error=str(e)
        )


@app.post("/api/refresh", response_model=IndexResponse)
async def refresh_endpoint():
    """Refresh the document index (adds new documents if found).
    
    For large document sets, this runs in background to avoid blocking.
    The operation processes files incrementally to prevent memory issues.
    
    Returns:
        IndexResponse with operation status
    """
    import asyncio
    import concurrent.futures
    
    def refresh_sync():
        """Run refresh in thread pool to avoid blocking."""
        try:
            return refresh_index()
        except Exception as e:
            logger.error(f"Error in refresh operation: {e}", exc_info=True)
            return {
                "status": "error",
                "message": f"Failed to refresh index: {str(e)}"
            }
    
    # Run refresh in background thread pool (non-blocking)
    loop = asyncio.get_event_loop()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    
    # Start the refresh operation
    future = loop.run_in_executor(executor, refresh_sync)
    
    # Return immediately with a message that refresh is in progress
    # For very large document sets, this prevents timeout
    return IndexResponse(
        status="processing",
        message="Index refresh started in background. Check logs for progress. This may take several minutes for large document sets."
    )


@app.post("/api/rebuild", response_model=IndexResponse)
async def rebuild_endpoint(force: bool = Query(False, description="Force rebuild even if index exists")):
    """Rebuild the document index from scratch.
    
    Args:
        force: If True, rebuilds even if index already exists
        
    Returns:
        IndexResponse with operation status
    """
    try:
        result = initialize_index(force_rebuild=force)
        return IndexResponse(**result)
    except Exception as e:
        logger.error(f"Error in rebuild endpoint: {e}", exc_info=True)
        return IndexResponse(
            status="error",
            message=f"Failed to rebuild index: {str(e)}"
        )


@app.get("/api/auto-refresh/status")
async def get_auto_refresh_status_endpoint():
    """Get current auto-refresh status.
    
    Returns:
        Dictionary with auto-refresh status and interval
    """
    return {
        "enabled": get_auto_refresh_status(),
        "interval_seconds": get_auto_refresh_interval()
    }


@app.post("/api/auto-refresh/toggle")
async def toggle_auto_refresh_endpoint(enabled: bool = Query(..., description="Enable or disable auto-refresh")):
    """Toggle auto-refresh on or off.
    
    Args:
        enabled: True to enable, False to disable
        
    Returns:
        Dictionary with new status
    """
    set_auto_refresh_status(enabled)
    return {
        "status": "success",
        "enabled": enabled,
        "message": f"Auto-refresh {'enabled' if enabled else 'disabled'}"
    }


@app.post("/api/auto-refresh/interval")
async def set_auto_refresh_interval_endpoint(interval: int = Query(..., ge=10, le=3600, description="Interval in seconds (10-3600)")):
    """Set auto-refresh interval.
    
    Args:
        interval: Interval in seconds (minimum 10, maximum 3600)
        
    Returns:
        Dictionary with new interval
    """
    try:
        set_auto_refresh_interval(interval)
        return {
            "status": "success",
            "interval_seconds": interval,
            "message": f"Auto-refresh interval set to {interval} seconds"
        }
    except ValueError as e:
        return {
            "status": "error",
            "message": str(e)
        }


@app.get("/api/index-operation-status")
async def get_index_operation_status_endpoint():
    """Get status of any ongoing index operation (rebuild or refresh).
    
    Returns:
        Dictionary with operation status including:
        - in_progress: bool
        - operation_type: str or None ("rebuild" or "refresh")
        - started_at: float or None (timestamp)
        - progress_message: str or None
        - elapsed_seconds: float or None
    """
    return get_index_operation_status()


@app.get("/api/chat/history", response_model=ChatHistoryResponse)
async def get_chat_history_endpoint(
    session_id: Optional[str] = Query(None, description="Session ID to retrieve history for"),
    user_id: Optional[str] = Query(None, description="User ID (optional, for user-specific sessions)"),
    max_messages: int = Query(500, ge=1, le=1000, description="Maximum number of messages to return")
):
    """Get chat history for a session.
    
    Users can retrieve their conversation history until they reset/clear the chat.
    If session_id is not provided, returns empty history (frontend should create a session first).
    
    Args:
        session_id: Session identifier (optional)
        user_id: User identifier (optional)
        max_messages: Maximum number of messages to return (default: 500, max: 1000)
        
    Returns:
        ChatHistoryResponse with messages array and metadata
        
    Example:
        GET /api/chat/history?session_id=abc123
        Returns: {
            "session_id": "abc123",
            "messages": [
                {"role": "user", "content": "What is WSU?"},
                {"role": "assistant", "content": "WSU is..."}
            ],
            "total_messages": 2,
            "created_at": 1234567890.0,
            "updated_at": 1234567890.0
        }
    """
    from wuchat_rag.chat_history import get_chat_history_manager
    
    conversation_manager = get_chat_history_manager()
    
    # If no session_id provided, return empty history
    if not session_id:
        return ChatHistoryResponse(
            session_id="",
            messages=[],
            total_messages=0
        )
    
    # Get session
    session = conversation_manager.get_session(session_id)
    
    if not session:
        # Session doesn't exist - return empty history
        return ChatHistoryResponse(
            session_id=session_id,
            messages=[],
            total_messages=0
        )
    
    # Get messages array
    messages_array = conversation_manager.get_messages_array(
        session_id=session_id,
        max_messages=max_messages
    )
    
    return ChatHistoryResponse(
        session_id=session_id,
        messages=messages_array,
        total_messages=len(session.messages),
        created_at=session.created_at,
        updated_at=session.updated_at
    )


@app.delete("/api/chat/session", response_model=ChatClearResponse)
async def clear_chat_session_endpoint(
    session_id: Optional[str] = Query(None, description="Old session ID (optional, will be deleted)"),
    user_id: Optional[str] = Query(None, description="User ID for new session (optional)")
):
    """Create a new chat session (replaces old session with fresh one).
    
    When user clicks "Clear Chat" or "New Chat", this creates a brand new session ID.
    The old session is deleted, and a new session is created with a fresh ID.
    
    Args:
        session_id: Optional old session ID to delete (if provided)
        user_id: Optional user identifier for the new session
        
    Returns:
        ChatClearResponse with new session_id
        
    Example:
        DELETE /api/chat/session?session_id=abc123&user_id=user1
        Returns: {
            "status": "success",
            "message": "New chat session created",
            "session_id": "xyz789"  # New session ID
        }
    """
    from wuchat_rag.chat_history import get_chat_history_manager
    
    conversation_manager = get_chat_history_manager()
    
    # Delete old session if provided (cleanup)
    if session_id:
        conversation_manager.delete_session(session_id)
    
    # Create a new session with fresh ID
    new_session_id = conversation_manager.create_session(user_id=user_id)
    
    return ChatClearResponse(
        status="success",
        message="New chat session created",
        session_id=new_session_id
    )


if __name__ == "__main__":
    import uvicorn
    
    # Configure uvicorn logging to respect our log level
    uvicorn_log_level = settings.LOG_LEVEL.lower()
    if uvicorn_log_level == "debug":
        uvicorn_log_level = "info"  # uvicorn uses "info" for its access logs even in debug mode
    
    # Also configure uvicorn's logger to respect our log level
    uvicorn_logger = logging.getLogger("uvicorn")
    uvicorn_logger.setLevel(log_level)
    uvicorn_access_logger = logging.getLogger("uvicorn.access")
    uvicorn_access_logger.setLevel(log_level)
    
    # Log startup information
    print(f"\n{'='*60}")
    print(f"Starting WuChat RAG API Server")
    print(f"{'='*60}")
    print(f"Log Level: {settings.LOG_LEVEL} (Python: {logging.getLevelName(log_level)})")
    print(f"Uvicorn Log Level: {uvicorn_log_level}")
    print(f"Environment WUCHAT_LOG_LEVEL: {os.getenv('WUCHAT_LOG_LEVEL', 'NOT SET')}")
    print(f"LLM Provider: {settings.LLM_PROVIDER}")
    if settings.LLM_PROVIDER.lower() == "vllm":
        print(f"vLLM Base URL: {settings.LOCAL_LLM_BASE_URL}")
        print(f"vLLM Model: {settings.LOCAL_LLM_MODEL}")
    print(f"{'='*60}\n")
    
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=8501,
        reload=True,  # Auto-reload on code changes (development)
        log_level=uvicorn_log_level,  # Set uvicorn's log level
        timeout_keep_alive=75,  # Keep connections alive for 75 seconds
        timeout_graceful_shutdown=30,  # Graceful shutdown timeout
        limit_concurrency=100,  # Max concurrent connections
        backlog=2048  # Connection backlog
    )

