#!/usr/bin/env python3
"""FastAPI backend server for WuChat RAG.

Provides REST API endpoints with CORS support for frontend integration.
Run with: uvicorn api_server:app --host 0.0.0.0 --port 8501 --reload
"""

import logging
from typing import Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from wuchat_rag.api import (
    initialize_index,
    refresh_index,
    answer_question,
    get_index_status
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="WuChat RAG API",
    description="REST API for WuChat RAG question-answering system",
    version="1.0.0"
)

# CORS configuration - allow requests from frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",  # React/Next.js default
        "http://127.0.0.1:3000",  # Alternative localhost
        # Add production origins here when deploying
        # "https://your-frontend-domain.com",
    ],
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


@app.post("/api/ask")
async def ask_endpoint(request: AskRequest):
    """Answer a question using the RAG pipeline (frontend-compatible endpoint).
    
    This endpoint accepts the frontend's request format with 'q' field.
    
    Args:
        request: AskRequest containing the query in 'q' field
        
    Returns:
        Response with answer, sources, and metadata in a format compatible with frontend
        
    Raises:
        HTTPException: If query is invalid or processing fails
    """
    try:
        # Extract query from 'q' field
        query = request.q
        if not query or not query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        
        # Get answer from RAG pipeline
        result = answer_question(query)
        
        # Return response in format expected by frontend
        return {
            "answer": result["answer"],
            "sources": result["sources"],
            "query": result["query"],
            "num_chunks_retrieved": result["num_chunks_retrieved"],
            "user_id": request.user_id,
            "session_id": request.session_id
        }
    except ValueError as e:
        # Validation errors (e.g., empty query, too long)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error in ask endpoint: {e}", exc_info=True)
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
    
    Returns:
        IndexResponse with operation status
    """
    try:
        result = refresh_index()
        return IndexResponse(**result)
    except Exception as e:
        logger.error(f"Error in refresh endpoint: {e}", exc_info=True)
        return IndexResponse(
            status="error",
            message=f"Failed to refresh index: {str(e)}"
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


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=8501,
        reload=True  # Auto-reload on code changes (development)
    )

