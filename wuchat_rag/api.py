"""Clean API functions for external access.

Provides high-level functions that can be called from frontends or wrapped
by FastAPI endpoints. All security and validation is handled internally.

Future API security note:
- When adding FastAPI endpoints, wrap these functions with:
  - Authentication (JWT tokens or API keys)
  - Rate limiting
  - Request validation middleware
  - CORS configuration
  - Input sanitization middleware (redundant but defense in depth)
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import os

from .config import settings
from .vectorstore import build_index, refresh_index_if_needed, ChromaVectorStore, EmbeddingModel
from .rag_pipeline import answer_question as _answer_question, RAGPipeline
from .ingest import load_documents_from_folder

logger = logging.getLogger(__name__)

# Global instances (lazy initialization)
_vector_store: Optional[ChromaVectorStore] = None
_embedding_model: Optional[EmbeddingModel] = None
_rag_pipeline: Optional[RAGPipeline] = None
_last_indexed_file_count: int = 0
_last_indexed_file_hashes: set = set()


def _get_document_files_info(docs_folder: Optional[Path] = None) -> Tuple[int, set]:
    """Get information about document files in the folder.
    
    Args:
        docs_folder: Optional override for docs folder
        
    Returns:
        Tuple of (file_count, set of file paths)
    """
    if docs_folder is None:
        docs_folder = settings.DOCS_ROOT
    
    if not docs_folder.exists():
        return 0, set()
    
    # Find all Markdown and PDF files recursively
    md_files = set(docs_folder.rglob("*.md"))
    pdf_files = set(docs_folder.rglob("*.pdf"))
    all_files = md_files | pdf_files
    
    return len(all_files), all_files


def _check_documents_changed(docs_folder: Optional[Path] = None) -> bool:
    """Check if documents in folder have changed since last indexing.
    
    Args:
        docs_folder: Optional override for docs folder
        
    Returns:
        True if documents have changed, False otherwise
    """
    global _last_indexed_file_count, _last_indexed_file_hashes
    
    current_count, current_files = _get_document_files_info(docs_folder)
    
    # If file count changed, definitely changed
    if current_count != _last_indexed_file_count:
        logger.info(f"Document count changed: {_last_indexed_file_count} -> {current_count}")
        return True
    
    # Check if any files are new (by path comparison)
    current_paths = {str(f) for f in current_files}
    if current_paths != _last_indexed_file_hashes:
        logger.info("New or removed documents detected")
        return True
    
    return False


def _update_indexed_files_info(docs_folder: Optional[Path] = None) -> None:
    """Update the tracking info for indexed files.
    
    Args:
        docs_folder: Optional override for docs folder
    """
    global _last_indexed_file_count, _last_indexed_file_hashes
    
    current_count, current_files = _get_document_files_info(docs_folder)
    _last_indexed_file_count = current_count
    _last_indexed_file_hashes = {str(f) for f in current_files}


def _ensure_initialized(auto_index: bool = True) -> Tuple[ChromaVectorStore, EmbeddingModel]:
    """Ensure vector store and embedding model are initialized.
    
    Args:
        auto_index: If True, automatically index documents if folder has files and index is empty/changed
    
    Returns:
        Tuple of (vector_store, embedding_model)
    """
    global _vector_store, _embedding_model
    
    if _vector_store is None or _embedding_model is None:
        logger.info("Initializing vector store and embedding model...")
        _vector_store, _embedding_model = build_index(force_rebuild=False)
        
        # Update tracking info after initial build
        _update_indexed_files_info()
    
    # Auto-index if enabled and documents have changed
    if auto_index and _vector_store is not None:
        if _check_documents_changed():
            logger.info("Documents changed detected, auto-indexing...")
            try:
                # Rebuild index with new documents
                chunks = load_documents_from_folder()
                if chunks:
                    texts = [chunk.text for chunk in chunks]
                    embeddings = _embedding_model.embed(texts)
                    _vector_store.clear()
                    _vector_store.add_chunks(chunks, embeddings)
                    _update_indexed_files_info()
                    logger.info(f"Auto-indexed {len(chunks)} chunks from documents folder")
            except Exception as e:
                logger.error(f"Error during auto-indexing: {e}")
    
    return _vector_store, _embedding_model


def get_rag_pipeline() -> RAGPipeline:
    """Get or create RAG pipeline instance.
    
    Returns:
        Initialized RAGPipeline instance
    """
    global _rag_pipeline
    
    # Always check for changes and auto-index if needed
    # This will update the vector store if documents changed
    vs, emb = _ensure_initialized(auto_index=True)
    
    # Recreate pipeline if it doesn't exist (it will use the updated vector store)
    if _rag_pipeline is None:
        _rag_pipeline = RAGPipeline(vs, emb)
    
    return _rag_pipeline


def initialize_index(force_rebuild: bool = False) -> Dict[str, str]:
    """Initialize or rebuild the document index.
    
    Args:
        force_rebuild: If True, clear existing index and rebuild
        
    Returns:
        Dictionary with status message
        
    Example:
        >>> result = initialize_index(force_rebuild=True)
        >>> print(result["status"])
    """
    try:
        global _vector_store, _embedding_model, _rag_pipeline
        
        logger.info(f"Initializing index (force_rebuild={force_rebuild})...")
        _vector_store, _embedding_model = build_index(force_rebuild=force_rebuild)
        
        # Reset pipeline to use new index
        _rag_pipeline = None
        
        count = _vector_store.count()
        
        # Update tracking info after indexing
        _update_indexed_files_info()
        
        return {
            "status": "success",
            "message": f"Index initialized with {count} document chunks"
        }
    
    except Exception as e:
        logger.error(f"Failed to initialize index: {e}")
        return {
            "status": "error",
            "message": f"Failed to initialize index: {str(e)}"
        }


def refresh_index() -> Dict[str, str]:
    """Refresh the index if documents have changed.
    
    Returns:
        Dictionary with status message
    """
    try:
        global _vector_store, _embedding_model
        
        vs, emb = _ensure_initialized()
        
        # Check if documents changed and auto-index if needed
        if _check_documents_changed():
            logger.info("Documents changed, rebuilding index...")
            chunks = load_documents_from_folder()
            if chunks:
                texts = [chunk.text for chunk in chunks]
                embeddings = emb.embed(texts)
                vs.clear()
                vs.add_chunks(chunks, embeddings)
                _update_indexed_files_info()
                count = vs.count()
                return {
                    "status": "success",
                    "message": f"Index refreshed with {count} document chunks"
                }
            else:
                vs.clear()
                _update_indexed_files_info()
                return {
                    "status": "success",
                    "message": "Index cleared (no documents found)"
                }
        else:
            refresh_index_if_needed(vs, emb)
            count = vs.count()
            return {
                "status": "success",
                "message": f"Index refreshed. Current chunks: {count}"
            }
    
    except Exception as e:
        logger.error(f"Failed to refresh index: {e}")
        return {
            "status": "error",
            "message": f"Failed to refresh index: {str(e)}"
        }


def answer_question(user_query: str) -> Dict:
    """Answer a question using the RAG pipeline.
    
    Args:
        user_query: User's question string
        
    Returns:
        Dictionary with keys:
        - answer: Generated answer string
        - sources: List of source metadata dictionaries
        - query: Sanitized query string
        - num_chunks_retrieved: Number of chunks used
        
    Raises:
        ValueError: If query is invalid
        
    Example:
        >>> result = answer_question("What is the refund policy?")
        >>> print(result["answer"])
        >>> for source in result["sources"]:
        ...     print(f"- {source['source_file']}")
    """
    logger.debug(f"answer_question called with query: '{user_query[:100]}...'")
    try:
        logger.debug("Getting RAG pipeline instance...")
        pipeline = get_rag_pipeline()
        logger.debug("Calling pipeline.answer_question...")
        response = pipeline.answer_question(user_query)
        
        logger.debug(f"Pipeline returned {len(response.sources)} sources")
        
        # Convert to dictionary
        return {
            "answer": response.answer,
            "sources": [
                {
                    "source_file": s.source_file,
                    "chunk_index": s.chunk_index,
                    "page_number": s.page_number,
                    "similarity_score": s.similarity_score,
                    "text_snippet": s.text_snippet
                }
                for s in response.sources
            ],
            "query": response.query,
            "num_chunks_retrieved": response.num_chunks_retrieved
        }
    
    except ValueError as e:
        # Re-raise validation errors with full context
        logger.error(f"ValueError in answer_question: {e}", exc_info=True)
        raise
    except Exception as e:
        logger.error(f"Unexpected error in answer_question: {type(e).__name__}: {e}", exc_info=True)
        raise ValueError("Failed to answer question. Please try again.") from e


def get_index_status() -> Dict:
    """Get status of the document index.
    
    Returns:
        Dictionary with index statistics
        
    Example:
        >>> status = get_index_status()
        >>> print(status["num_chunks"])
    """
    try:
        vs, _ = _ensure_initialized()
        count = vs.count()
        
        return {
            "status": "ready" if count > 0 else "empty",
            "num_chunks": count,
            "docs_root": str(settings.DOCS_ROOT),
            "index_path": str(settings.CHROMA_PERSIST_DIR)
        }
    
    except Exception as e:
        logger.error(f"Error getting index status: {e}")
        return {
            "status": "error",
            "error": str(e)
        }


# Future FastAPI endpoint examples (commented for reference):
"""
from fastapi import FastAPI, HTTPException, Depends, Header
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="WuChat RAG API")

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Configure as needed
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Authentication (example with API key)
security = HTTPBearer()

async def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    api_key = credentials.credentials
    # Validate API key (implement your logic)
    if not is_valid_api_key(api_key):
        raise HTTPException(status_code=401, detail="Invalid API key")
    return api_key

@app.post("/api/answer")
async def answer_endpoint(query: str, api_key: str = Depends(verify_token)):
    try:
        result = answer_question(query)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/api/status")
async def status_endpoint(api_key: str = Depends(verify_token)):
    return get_index_status()

@app.post("/api/rebuild")
async def rebuild_endpoint(force: bool = False, api_key: str = Depends(verify_token)):
    return initialize_index(force_rebuild=force)
"""

