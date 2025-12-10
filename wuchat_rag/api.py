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
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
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
_last_indexed_file_mtimes: Dict[str, float] = {}  # Track file modification times

# Index operation status tracking
_index_operation_status: Dict[str, Any] = {
    "in_progress": False,
    "operation_type": None,  # "rebuild" or "refresh"
    "started_at": None,
    "progress_message": None
}


def _get_document_files_info(docs_folder: Optional[Path] = None) -> Tuple[int, set, Dict[str, float]]:
    """Get information about document files in the folder.
    
    Args:
        docs_folder: Optional override for docs folder
        
    Returns:
        Tuple of (file_count, set of file paths, dict of file_path -> mtime)
    """
    if docs_folder is None:
        docs_folder = settings.DOCS_ROOT
    
    if not docs_folder.exists():
        return 0, set(), {}
    
    # Find all Markdown and PDF files recursively
    md_files = set(docs_folder.rglob("*.md"))
    pdf_files = set(docs_folder.rglob("*.pdf"))
    all_files = md_files | pdf_files
    
    # Get modification times for all files
    file_mtimes = {}
    for file_path in all_files:
        try:
            file_mtimes[str(file_path)] = file_path.stat().st_mtime
        except (OSError, ValueError) as e:
            logger.warning(f"Could not get mtime for {file_path}: {e}")
    
    return len(all_files), all_files, file_mtimes


def _check_documents_changed(docs_folder: Optional[Path] = None) -> bool:
    """Check if documents in folder have changed since last indexing.
    
    Checks for:
    - New files
    - Deleted files
    - Updated files (by modification time)
    
    Args:
        docs_folder: Optional override for docs folder
        
    Returns:
        True if documents have changed, False otherwise
    """
    global _last_indexed_file_count, _last_indexed_file_hashes, _last_indexed_file_mtimes
    
    current_count, current_files, current_mtimes = _get_document_files_info(docs_folder)
    current_paths = {str(f) for f in current_files}
    
    # If file count changed, definitely changed
    if current_count != _last_indexed_file_count:
        logger.info(f"Document count changed: {_last_indexed_file_count} -> {current_count}")
        return True
    
    # Check if any files are new or removed (by path comparison)
    if current_paths != _last_indexed_file_hashes:
        logger.info("New or removed documents detected")
        return True
    
    # Check if any existing files have been modified (by mtime comparison)
    for file_path, current_mtime in current_mtimes.items():
        if file_path in _last_indexed_file_mtimes:
            if current_mtime != _last_indexed_file_mtimes[file_path]:
                logger.info(f"File modified detected: {file_path}")
                return True
    
    return False


def _update_indexed_files_info(docs_folder: Optional[Path] = None) -> None:
    """Update the tracking info for indexed files.
    
    Args:
        docs_folder: Optional override for docs folder
    """
    global _last_indexed_file_count, _last_indexed_file_hashes, _last_indexed_file_mtimes
    
    current_count, current_files, current_mtimes = _get_document_files_info(docs_folder)
    _last_indexed_file_count = current_count
    _last_indexed_file_hashes = {str(f) for f in current_files}
    _last_indexed_file_mtimes = current_mtimes.copy()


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
    
    Note: Auto-indexing is disabled during queries to prevent blocking.
    Use /api/refresh endpoint to proactively index new documents.
    
    Returns:
        Initialized RAGPipeline instance
    """
    global _rag_pipeline
    
    # Disable auto-indexing during queries to prevent blocking and memory issues
    # Users should call /api/refresh endpoint to proactively index new documents
    vs, emb = _ensure_initialized(auto_index=False)
    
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
    global _index_operation_status
    
    try:
        global _vector_store, _embedding_model, _rag_pipeline
        
        # Set operation status
        _index_operation_status = {
            "in_progress": True,
            "operation_type": "rebuild",
            "started_at": time.time(),
            "progress_message": "Starting index rebuild..."
        }
        
        logger.info(f"Initializing index (force_rebuild={force_rebuild})...")
        _index_operation_status["progress_message"] = "Loading documents and generating embeddings..."
        _vector_store, _embedding_model = build_index(force_rebuild=force_rebuild)
        
        # Reset pipeline to use new index
        _rag_pipeline = None
        
        _index_operation_status["progress_message"] = "Finalizing index..."
        count = _vector_store.count()
        
        # Update tracking info after indexing
        _update_indexed_files_info()
        
        # Clear operation status
        _index_operation_status = {
            "in_progress": False,
            "operation_type": None,
            "started_at": None,
            "progress_message": None
        }
        
        return {
            "status": "success",
            "message": f"Index initialized with {count} document chunks"
        }
    
    except Exception as e:
        logger.error(f"Failed to initialize index: {e}")
        # Clear operation status on error
        _index_operation_status = {
            "in_progress": False,
            "operation_type": None,
            "started_at": None,
            "progress_message": None
        }
        return {
            "status": "error",
            "message": f"Failed to initialize index: {str(e)}"
        }


def refresh_index() -> Dict[str, str]:
    """Refresh the index if documents have changed.
    
    Uses incremental indexing for large document sets:
    - Only processes new or changed documents
    - Removes chunks from deleted documents
    - Processes in batches to avoid memory issues
    
    Returns:
        Dictionary with status message
    """
    global _index_operation_status
    
    try:
        global _vector_store, _embedding_model, _rag_pipeline
        
        # Set operation status
        _index_operation_status = {
            "in_progress": True,
            "operation_type": "refresh",
            "started_at": time.time(),
            "progress_message": "Checking for document changes..."
        }
        
        vs, emb = _ensure_initialized(auto_index=False)
        
        # Get current files from filesystem and indexed files from vector store
        _, current_files, current_mtimes = _get_document_files_info()
        current_file_count = len(current_files)
        
        # Get count of indexed files (from actual index, not tracking variables)
        try:
            all_indexed = vs.collection.get(limit=100000)
            indexed_source_files = set()
            if all_indexed.get("metadatas"):
                for meta in all_indexed["metadatas"]:
                    if meta and meta.get("source_file"):
                        indexed_source_files.add(meta["source_file"])
            indexed_file_count = len(indexed_source_files)
        except Exception:
            indexed_file_count = 0
        
        # Check if documents changed OR if index is incomplete
        # This handles the case where rebuild stopped early but tracking info was updated
        documents_changed = _check_documents_changed()
        index_incomplete = indexed_file_count < current_file_count
        
        if not documents_changed and not index_incomplete:
            count = vs.count()
            # Clear operation status (no work needed)
            _index_operation_status = {
                "in_progress": False,
                "operation_type": None,
                "started_at": None,
                "progress_message": None
            }
            return {
                "status": "success",
                "message": f"No changes detected. Current chunks: {count}"
            }
        
        # Log if index is incomplete (rebuild likely stopped early)
        if index_incomplete:
            missing_count = current_file_count - indexed_file_count
            logger.warning(
                f"Index is incomplete: {indexed_file_count} files indexed but {current_file_count} files exist "
                f"({missing_count} files missing). This may indicate a previous rebuild stopped early."
            )
        
        # Determine if we should do full rebuild or incremental refresh
        # Strategy: If many files changed (>50 files or >30% of total), use full rebuild for better reliability
        
        # Decide: use full rebuild for large changes, incremental for small changes
        should_rebuild = False
        if indexed_file_count == 0:
            should_rebuild = True
            logger.info("Index is empty, using full rebuild instead of incremental refresh")
        elif current_file_count > 0:
            # Calculate file count change
            file_count_change = abs(current_file_count - indexed_file_count)
            change_percentage = (file_count_change / max(current_file_count, indexed_file_count, 1)) * 100
            
            # For incomplete indexes (missing files), prefer incremental refresh - it's faster and handles missing files correctly
            # Only use rebuild for incomplete indexes if change is very large (>100 files AND >50% change)
            if index_incomplete:
                # For incomplete indexes, use more lenient thresholds to prefer incremental refresh
                if file_count_change > 100 and change_percentage > 50:
                    should_rebuild = True
                    logger.info(
                        f"Index is incomplete with very large change ({file_count_change} files, {change_percentage:.1f}% change), "
                        f"using full rebuild for better reliability"
                    )
                else:
                    should_rebuild = False
                    logger.info(
                        f"Index is incomplete ({indexed_file_count}/{current_file_count} files indexed, "
                        f"{file_count_change} files missing, {change_percentage:.1f}% change). "
                        f"Using incremental refresh to add missing files (faster and preserves existing data)."
                    )
            else:
                # For other changes (new files, updates), use standard thresholds
                if file_count_change > 50 or change_percentage > 30:
                    should_rebuild = True
                    logger.info(
                        f"Large change detected ({file_count_change} files, {change_percentage:.1f}% change), "
                        f"using full rebuild instead of incremental refresh for better reliability"
                    )
        
        if should_rebuild:
            # Use full rebuild for large changes - more reliable and actually faster
            logger.info("Performing full rebuild (more reliable for large changes)...")
            _index_operation_status["progress_message"] = "Performing full rebuild..."
            _index_operation_status["operation_type"] = "rebuild"
            _vector_store, _embedding_model = build_index(force_rebuild=True)
            _rag_pipeline = None
            count = _vector_store.count()
            _update_indexed_files_info()
            # Clear operation status
            _index_operation_status = {
                "in_progress": False,
                "operation_type": None,
                "started_at": None,
                "progress_message": None
            }
            return {
                "status": "success",
                "message": f"Index rebuilt with {count} document chunks"
            }
        
        logger.info("Documents changed, performing incremental index update (small change)...")
        _index_operation_status["progress_message"] = "Performing incremental refresh..."
        
        # Get current indexed files from vector store
        # Note: source_file in index is sanitized (e.g., "subdir_file.md"), not full path
        existing_source_files = set()
        existing_source_to_path = {}  # Map source_file -> original file path
        try:
            existing_results = vs.collection.get()
            if existing_results.get("metadatas"):
                for metadata in existing_results["metadatas"]:
                    if metadata.get("source_file"):
                        source_file = metadata["source_file"]
                        existing_source_files.add(source_file)
                        # Try to reconstruct original path from source_file
                        # This is approximate - we'll use filesystem comparison for accuracy
        except Exception as e:
            logger.warning(f"Could not get existing files from index: {e}")
        
        # Get current files from filesystem (without loading all chunks)
        _, current_files, current_mtimes = _get_document_files_info()
        current_file_paths = {str(f) for f in current_files}
        
        # Build mapping: filesystem path -> sanitized source_file name
        from .security import safe_filename
        docs_folder = settings.DOCS_ROOT
        path_to_source_file = {}
        source_file_to_path = {}
        
        for file_path in current_files:
            file_path_str = str(file_path)
            try:
                rel_path = file_path.relative_to(docs_folder)
                source_file = safe_filename(str(rel_path).replace("/", "_"))
            except ValueError:
                source_file = safe_filename(file_path.name)
            path_to_source_file[file_path_str] = source_file
            source_file_to_path[source_file] = file_path_str
        
        # Find new files (files whose source_file is not in existing index)
        new_files = set()
        for file_path_str in current_file_paths:
            source_file = path_to_source_file[file_path_str]
            if source_file not in existing_source_files:
                new_files.add(file_path_str)
        
        # Find deleted files (source_files in index but not in filesystem)
        deleted_source_files = existing_source_files - set(source_file_to_path.keys())
        
        # Find updated files (files that exist in both but have different mtime)
        updated_files = set()
        for file_path_str in current_file_paths:
            source_file = path_to_source_file[file_path_str]
            if source_file in existing_source_files:
                # File exists in index, check if it's been modified
                if file_path_str in _last_indexed_file_mtimes:
                    if current_mtimes.get(file_path_str, 0) != _last_indexed_file_mtimes[file_path_str]:
                        updated_files.add(file_path_str)
                        logger.info(f"File updated detected: {file_path_str}")
        
        # Remove chunks from deleted files
        if deleted_source_files:
            logger.info(f"Removing {len(deleted_source_files)} deleted file(s) from index...")
            for deleted_source_file in deleted_source_files:
                try:
                    # Get all chunk IDs for this source_file
                    results = vs.collection.get(
                        where={"source_file": deleted_source_file}
                    )
                    if results.get("ids"):
                        vs.collection.delete(ids=results["ids"])
                        logger.info(f"Removed {len(results['ids'])} chunks from deleted file: {deleted_source_file}")
                except Exception as e:
                    logger.warning(f"Error removing chunks for {deleted_source_file}: {e}")
        
        # Treat updated files as deleted first (remove old chunks), then as new (re-index)
        if updated_files:
            logger.info(f"Found {len(updated_files)} updated file(s), removing old chunks and re-indexing...")
            for updated_file_path in updated_files:
                source_file = path_to_source_file[updated_file_path]
                try:
                    # Remove old chunks for this file
                    results = vs.collection.get(
                        where={"source_file": source_file}
                    )
                    if results.get("ids"):
                        vs.collection.delete(ids=results["ids"])
                        logger.info(f"Removed {len(results['ids'])} old chunks from updated file: {source_file}")
                except Exception as e:
                    logger.warning(f"Error removing old chunks for {updated_file_path}: {e}")
            
            # Add updated files to new_files so they get re-indexed
            new_files.update(updated_files)
        
        # Process new files incrementally (file by file to avoid memory issues)
        if new_files:
            logger.info(f"Processing {len(new_files)} new file(s) incrementally...")
            _index_operation_status["progress_message"] = f"Processing {len(new_files)} new file(s)..."
            total_chunks_indexed = 0
            files_processed = 0
            files_failed = []
            
            # Import here to avoid circular dependency
            from .ingest import load_markdown, load_pdf, chunk_text_markdown, chunk_text_pdf
            from .security import safe_filename
            
            docs_folder = settings.DOCS_ROOT
            
            for file_path_str in new_files:
                file_path_obj = Path(file_path_str)
                try:
                    # Get relative path for source file name
                    try:
                        rel_path = file_path_obj.relative_to(docs_folder)
                        source_file = safe_filename(str(rel_path).replace("/", "_"))
                    except ValueError:
                        source_file = safe_filename(file_path_obj.name)
                    
                    chunks = []
                    
                    # Load and chunk this file only
                    if file_path_obj.suffix.lower() == '.md':
                        text, source_url = load_markdown(file_path_obj)
                        chunks = chunk_text_markdown(
                            text=text,
                            chunk_size=settings.CHUNK_SIZE,
                            chunk_overlap=settings.CHUNK_OVERLAP,
                            source_file=source_file,
                            source_url=source_url
                        )
                    elif file_path_obj.suffix.lower() == '.pdf':
                        text, source_url = load_pdf(file_path_obj)
                        chunks = chunk_text_pdf(
                            text=text,
                            chunk_size=settings.CHUNK_SIZE,
                            chunk_overlap=settings.CHUNK_OVERLAP,
                            source_file=source_file
                        )
                    else:
                        logger.warning(f"Skipping unsupported file type: {file_path_str}")
                        continue
                    
                    if not chunks:
                        continue
                    
                    logger.info(f"Processing file: {file_path_obj.name} ({len(chunks)} chunks)...")
                    
                    # Process chunks in smaller batches to avoid memory issues
                    chunk_batch_size = 50  # Smaller batches for very large files
                    embedding_batch_size = 16  # Even smaller for embeddings
                    
                    for i in range(0, len(chunks), chunk_batch_size):
                        batch_chunks = chunks[i:i + chunk_batch_size]
                        batch_num = (i // chunk_batch_size) + 1
                        total_batches = (len(chunks) + chunk_batch_size - 1) // chunk_batch_size
                        
                        if batch_num % 10 == 0 or batch_num == total_batches:
                            logger.info(f"  Batch {batch_num}/{total_batches} ({len(batch_chunks)} chunks)...")
                        
                        texts = [chunk.text for chunk in batch_chunks]
                        embeddings = emb.embed(texts, batch_size=embedding_batch_size)
                        vs.add_chunks(batch_chunks, embeddings)
                        total_chunks_indexed += len(batch_chunks)
                    
                    logger.info(f"  ✓ Indexed {len(chunks)} chunks from {file_path_obj.name}")
                    files_processed += 1
                    
                    # Log progress every 20 files
                    if files_processed % 20 == 0:
                        progress_pct = (files_processed / len(new_files)) * 100
                        logger.info(f"Progress: {files_processed}/{len(new_files)} files processed ({progress_pct:.1f}%), {total_chunks_indexed} chunks indexed so far...")
                    
                except Exception as e:
                    files_failed.append((file_path_obj.name, str(e)))
                    logger.error(f"Error processing file {file_path_str}: {e}", exc_info=True)
                    continue
            
            logger.info(f"✓ Successfully indexed {total_chunks_indexed} new chunks from {files_processed}/{len(new_files)} file(s)")
            if files_failed:
                logger.warning(f"Failed to index {len(files_failed)} file(s):")
                for failed_file, error in files_failed[:10]:  # Show first 10
                    logger.warning(f"  - {failed_file}: {error}")
                if len(files_failed) > 10:
                    logger.warning(f"  ... and {len(files_failed) - 10} more files")
        else:
            logger.info("No new files to index")
        
        # Update tracking info
        _update_indexed_files_info()
        
        # Reset pipeline to use updated index
        _rag_pipeline = None
        
        count = vs.count()
        
        # Validate that all expected files were indexed
        # Get all current files from filesystem
        _, current_files, _ = _get_document_files_info()
        from .security import safe_filename
        expected_source_files = set()
        for file_path in current_files:
            try:
                rel_path = file_path.relative_to(settings.DOCS_ROOT)
                source_file = safe_filename(str(rel_path).replace("/", "_"))
            except ValueError:
                source_file = safe_filename(file_path.name)
            expected_source_files.add(source_file)
        
        # Get all indexed source files
        try:
            all_results = vs.collection.get(limit=100000)
            indexed_source_files = set()
            if all_results.get('metadatas'):
                for meta in all_results['metadatas']:
                    if meta and 'source_file' in meta:
                        indexed_source_files.add(meta['source_file'])
            
            indexed_file_count = len(indexed_source_files)
            expected_file_count = len(expected_source_files)
            missing_files = expected_source_files - indexed_source_files
            
            logger.info(f"Index validation: {indexed_file_count}/{expected_file_count} source files indexed")
            
            if missing_files:
                logger.warning(f"Missing {len(missing_files)} source files from index:")
                for missing_file in sorted(list(missing_files))[:10]:  # Show first 10
                    logger.warning(f"  - {missing_file}")
                if len(missing_files) > 10:
                    logger.warning(f"  ... and {len(missing_files) - 10} more files")
            else:
                logger.info("✓ All source files successfully indexed!")
        except Exception as e:
            logger.warning(f"Could not validate index completeness: {e}")
        
        # Build summary message
        summary_parts = []
        if new_files:
            summary_parts.append(f"{len(new_files)} new file(s)")
        if deleted_source_files:
            summary_parts.append(f"{len(deleted_source_files)} deleted file(s)")
        if updated_files:
            summary_parts.append(f"{len(updated_files)} updated file(s)")
        
        if summary_parts:
            summary = ", ".join(summary_parts)
            message = f"Index refreshed: {summary}. Total chunks: {count}"
        else:
            message = f"Index refreshed. Total chunks: {count}"
        
        # Clear operation status
        _index_operation_status = {
            "in_progress": False,
            "operation_type": None,
            "started_at": None,
            "progress_message": None
        }
        
        return {
            "status": "success",
            "message": message
        }
    
    except Exception as e:
        logger.error(f"Failed to refresh index: {e}", exc_info=True)
        # Clear operation status on error
        _index_operation_status = {
            "in_progress": False,
            "operation_type": None,
            "started_at": None,
            "progress_message": None
        }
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


def get_index_operation_status() -> Dict[str, Any]:
    """Get status of any ongoing index operation (rebuild or refresh).
    
    Returns:
        Dictionary with operation status including:
        - in_progress: bool
        - operation_type: str or None ("rebuild" or "refresh")
        - started_at: float or None (timestamp)
        - progress_message: str or None
        - elapsed_seconds: float or None
    """
    global _index_operation_status
    
    status = _index_operation_status.copy()
    
    # Calculate elapsed time if operation is in progress
    if status["in_progress"] and status["started_at"]:
        status["elapsed_seconds"] = time.time() - status["started_at"]
    else:
        status["elapsed_seconds"] = None
    
    return status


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

