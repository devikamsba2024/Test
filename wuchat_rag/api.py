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
from typing import Dict, List, Optional, Tuple, Any, Union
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
    
    # Find all Markdown files recursively (PDF support removed for now)
    md_files = set(docs_folder.rglob("*.md"))
    all_files = md_files
    
    # Debug: Log file types detected
    logger.debug(f"File detection: {len(md_files)} .md files found")
    if md_files:
        logger.debug(f"Markdown files: {[str(f.relative_to(docs_folder) if f.is_relative_to(docs_folder) else f) for f in list(md_files)[:5]]}")
    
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
        # For large indexes (200k+ chunks), we need to get all chunks to count unique source files
        # ChromaDB's get() without limit returns all chunks, but may be slow for very large collections
        try:
            total_chunks = vs.collection.count()
            logger.debug(f"Total chunks in index: {total_chunks}")
            
            # For very large collections, get all chunks (no limit)
            # This may take a moment but ensures accurate file count
            if total_chunks > 100000:
                logger.info(f"Large index detected ({total_chunks} chunks), fetching all chunks to count unique files...")
            
            # Get all chunks - ChromaDB's get() without limit returns all
            # Note: This may be memory-intensive for very large indexes, but necessary for accuracy
            all_indexed = vs.collection.get()
            indexed_source_files = set()
            if all_indexed.get("metadatas"):
                for meta in all_indexed["metadatas"]:
                    if meta and meta.get("source_file"):
                        indexed_source_files.add(meta["source_file"])
            indexed_file_count = len(indexed_source_files)
            
            logger.info(
                f"Index contains {indexed_file_count} unique source files "
                f"(from {len(all_indexed.get('ids', []))} total chunks, collection reports {total_chunks} chunks)"
            )
        except Exception as e:
            logger.warning(f"Error getting indexed file count: {e}")
            indexed_file_count = 0
        
        # Check if documents changed (new files, deleted files, or updated files)
        # Refresh index only processes new/changed files, not incomplete indexes
        # For incomplete indexes, use rebuild index instead
        documents_changed = _check_documents_changed()
        
        if not documents_changed:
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
        
        # Refresh index only handles new/changed files, not incomplete indexes
        # If index is incomplete, user should use rebuild index instead
        logger.info("Documents changed, performing incremental index update (new/changed files only)...")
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
                    
                    # Load and chunk this file only (only .md files supported for now)
                    if file_path_obj.suffix.lower() == '.md':
                        raw_text, source_url = load_markdown(file_path_obj, return_raw=True)
                        chunks = chunk_text_markdown(
                            text=raw_text,
                            chunk_size=settings.CHUNK_SIZE,
                            chunk_overlap=settings.CHUNK_OVERLAP,
                            source_file=source_file,
                            source_url=source_url,
                            is_raw_text=True
                        )
                    else:
                        logger.debug(f"Skipping unsupported file type: {file_path_str} (only .md files are supported)")
                        continue
                    
                    if not chunks:
                        continue
                    
                    logger.info(f"Processing file: {file_path_obj.name} ({len(chunks)} chunks)...")
                    
                    # Process chunks in batches (configurable for memory efficiency)
                    chunk_batch_size = settings.REFRESH_CHUNK_BATCH_SIZE  # Configurable (default: 100 for 8GB RAM)
                    embedding_batch_size = settings.REFRESH_EMBEDDING_BATCH_SIZE  # Configurable (default: 32 for 8GB RAM)
                    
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
        
        # Validate index completeness (only when refresh_index is called)
        # Check for new documents or changes to existing documents
        _index_operation_status["progress_message"] = "Validating index completeness..."
        try:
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
            
            # Get all indexed source files (check all chunks for accuracy)
            total_chunks = vs.collection.count()
            if total_chunks > 100000:
                logger.info(f"Large index detected ({total_chunks} chunks), fetching all chunks for validation...")
            all_results = vs.collection.get()  # Get ALL chunks for accurate validation
            indexed_source_files = set()
            if all_results.get('metadatas'):
                for meta in all_results['metadatas']:
                    if meta and 'source_file' in meta:
                        indexed_source_files.add(meta['source_file'])
            
            indexed_file_count = len(indexed_source_files)
            expected_file_count = len(expected_source_files)
            missing_files = expected_source_files - indexed_source_files
            
            # Calculate what was actually processed in this refresh
            processed_source_files = set()
            if new_files:
                for file_path_str in new_files:
                    file_path_obj = Path(file_path_str)
                    try:
                        rel_path = file_path_obj.relative_to(settings.DOCS_ROOT)
                        source_file = safe_filename(str(rel_path).replace("/", "_"))
                        processed_source_files.add(source_file)
                    except ValueError:
                        processed_source_files.add(safe_filename(file_path_obj.name))
            
            # Files that are truly missing (not just being processed)
            truly_missing = missing_files - processed_source_files
            
            logger.info(f"Index validation: {indexed_file_count}/{expected_file_count} source files indexed")
            
            if new_files or updated_files:
                # Show what was processed in this refresh
                if new_files:
                    logger.info(f"✓ Processed {len(new_files)} new file(s) in this refresh")
                if updated_files:
                    logger.info(f"✓ Updated {len(updated_files)} modified file(s) in this refresh")
            
            if truly_missing:
                # Files that should be indexed but aren't (may need rebuild)
                logger.warning(f"Found {len(truly_missing)} source files not in index (may need rebuild):")
                for missing_file in sorted(list(truly_missing))[:10]:  # Show first 10
                    logger.warning(f"  - {missing_file}")
                if len(truly_missing) > 10:
                    logger.warning(f"  ... and {len(truly_missing) - 10} more files")
            elif not missing_files:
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


def sync_index_with_hashes() -> Dict[str, Any]:
    """Sync the index using hash-based change detection from scraper pipeline.

    Compares content hashes between scraper hash file and Qdrant metadata to:
    - Ingest new documents (URL in scraper but not in Qdrant)
    - Re-ingest updated documents (URL exists but hash differs)
    - Delete removed documents (URL in Qdrant but not in scraper)

    This is more accurate than mtime-based detection as it uses the same
    hash computed by the scraper pipeline.

    Returns:
        Dictionary with sync statistics and status
    """
    global _index_operation_status

    try:
        global _vector_store, _embedding_model, _rag_pipeline

        # Set operation status
        _index_operation_status = {
            "in_progress": True,
            "operation_type": "hash_sync",
            "started_at": time.time(),
            "progress_message": "Loading hash registry..."
        }

        vs, emb = _ensure_initialized(auto_index=False)

        # Import hash sync utilities
        from .hash_sync import HashRegistry, DocumentSyncManager, build_url_to_filepath_mapping

        # Initialize hash registry
        hash_registry = HashRegistry()
        if not hash_registry.load():
            _index_operation_status = {
                "in_progress": False,
                "operation_type": None,
                "started_at": None,
                "progress_message": None
            }
            return {
                "status": "error",
                "message": "Could not load scraper hash file. Check WUCHAT_SCRAPER_HASH_FILE configuration."
            }

        # Create sync manager
        sync_manager = DocumentSyncManager(vs, hash_registry)

        # Compare hashes
        _index_operation_status["progress_message"] = "Comparing hashes..."
        new_urls, updated_urls, removed_urls = sync_manager.compare_hashes()

        # Build URL to filepath mapping for processing
        url_to_filepath = build_url_to_filepath_mapping(settings.DOCS_ROOT)

        stats = {
            "new_documents": len(new_urls),
            "updated_documents": len(updated_urls),
            "removed_documents": len(removed_urls),
            "processed_new": 0,
            "processed_updated": 0,
            "processed_removed": 0,
            "failed": []
        }

        # Handle removed documents (delete from Qdrant)
        if removed_urls:
            _index_operation_status["progress_message"] = f"Removing {len(removed_urls)} deleted document(s)..."
            for url in removed_urls:
                try:
                    # Reconstruct full URL for deletion
                    full_url = f"https://{url}" if not url.startswith("http") else url
                    deleted_count = vs.delete_by_url(full_url)
                    if deleted_count > 0:
                        stats["processed_removed"] += 1
                        logger.info(f"Removed {deleted_count} chunks for deleted URL: {url}")
                except Exception as e:
                    logger.warning(f"Error removing chunks for {url}: {e}")
                    stats["failed"].append({"url": url, "operation": "delete", "error": str(e)})

        # Handle updated documents (delete old, then ingest new)
        if updated_urls:
            _index_operation_status["progress_message"] = f"Updating {len(updated_urls)} modified document(s)..."
            for url in updated_urls:
                try:
                    # Delete old chunks
                    full_url = f"https://{url}" if not url.startswith("http") else url
                    vs.delete_by_url(full_url)
                    # Add to new_urls for re-ingestion
                    new_urls.add(url)
                    stats["processed_updated"] += 1
                except Exception as e:
                    logger.warning(f"Error updating chunks for {url}: {e}")
                    stats["failed"].append({"url": url, "operation": "update", "error": str(e)})

        # Handle new documents (ingest)
        if new_urls:
            _index_operation_status["progress_message"] = f"Ingesting {len(new_urls)} new/updated document(s)..."
            from .ingest import load_markdown, chunk_text_markdown
            from .security import safe_filename

            total_chunks_indexed = 0
            files_processed = 0

            for url in new_urls:
                try:
                    # Find file path for this URL
                    file_path_rel = url_to_filepath.get(url)
                    if not file_path_rel:
                        logger.debug(f"No file path found for URL: {url}")
                        continue

                    file_path = settings.DOCS_ROOT / file_path_rel

                    if not file_path.exists():
                        logger.debug(f"File does not exist: {file_path}")
                        continue

                    # Load and process the file
                    raw_text, source_url = load_markdown(file_path, return_raw=True)

                    # Get source file name and relative path
                    source_file = safe_filename(file_path_rel.replace("/", "_"))

                    # Get content hash from registry
                    content_hash = hash_registry.get_hash(url)

                    # Chunk the document
                    file_chunks = chunk_text_markdown(
                        text=raw_text,
                        chunk_size=settings.CHUNK_SIZE,
                        chunk_overlap=settings.CHUNK_OVERLAP,
                        source_file=source_file,
                        source_url=source_url,
                        is_raw_text=True
                    )

                    # Add content_hash and file_path to all chunks
                    for chunk in file_chunks:
                        chunk.content_hash = content_hash
                        chunk.file_path = file_path_rel

                    if file_chunks:
                        # Generate embeddings and add to vector store
                        texts = [chunk.text for chunk in file_chunks]
                        embeddings = emb.embed(texts, batch_size=settings.REFRESH_EMBEDDING_BATCH_SIZE)
                        vs.add_chunks(file_chunks, embeddings)
                        total_chunks_indexed += len(file_chunks)
                        files_processed += 1
                        stats["processed_new"] += 1

                        if files_processed % 50 == 0:
                            logger.info(f"Progress: {files_processed}/{len(new_urls)} files, {total_chunks_indexed} chunks indexed")

                except Exception as e:
                    logger.error(f"Error processing {url}: {e}")
                    stats["failed"].append({"url": url, "operation": "ingest", "error": str(e)})

            logger.info(f"Ingested {total_chunks_indexed} chunks from {files_processed} files")

        # Update tracking info
        _update_indexed_files_info()

        # Reset pipeline to use updated index
        _rag_pipeline = None

        # Clear operation status
        _index_operation_status = {
            "in_progress": False,
            "operation_type": None,
            "started_at": None,
            "progress_message": None
        }

        # Build summary message
        total_count = vs.count()
        summary_parts = []
        if stats["processed_new"] > 0:
            summary_parts.append(f"{stats['processed_new']} new")
        if stats["processed_updated"] > 0:
            summary_parts.append(f"{stats['processed_updated']} updated")
        if stats["processed_removed"] > 0:
            summary_parts.append(f"{stats['processed_removed']} removed")

        if summary_parts:
            message = f"Hash-based sync complete: {', '.join(summary_parts)}. Total chunks: {total_count}"
        else:
            message = f"No changes detected by hash comparison. Total chunks: {total_count}"

        return {
            "status": "success",
            "message": message,
            "stats": stats
        }

    except Exception as e:
        logger.error(f"Failed to sync index with hashes: {e}", exc_info=True)
        _index_operation_status = {
            "in_progress": False,
            "operation_type": None,
            "started_at": None,
            "progress_message": None
        }
        return {
            "status": "error",
            "message": f"Failed to sync index: {str(e)}"
        }


def get_sync_status() -> Dict[str, Any]:
    """Get status of hash-based sync (comparison between scraper hashes and Qdrant).

    Returns:
        Dictionary with sync statistics
    """
    try:
        from .hash_sync import HashRegistry, DocumentSyncManager

        vs, _ = _ensure_initialized(auto_index=False)

        hash_registry = HashRegistry()
        if not hash_registry.load():
            return {
                "status": "error",
                "message": "Could not load scraper hash file"
            }

        sync_manager = DocumentSyncManager(vs, hash_registry)
        return {
            "status": "success",
            **sync_manager.get_sync_stats()
        }

    except Exception as e:
        logger.error(f"Error getting sync status: {e}")
        return {
            "status": "error",
            "error": str(e)
        }


def answer_question(user_query: str, conversation_history: Optional[str] = None, conversation_messages: Optional[List[Dict]] = None) -> Dict:
    """Answer a question using the RAG pipeline.

    Args:
        user_query: User's question string
        conversation_history: Optional conversation history context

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
    logger.info(f"[API] answer_question called with query: '{user_query[:100]}...'")
    logger.info(f"[API] conversation_messages type: {type(conversation_messages)}, value: {conversation_messages}")
    logger.info(f"[API] conversation_history type: {type(conversation_history)}, value: {conversation_history[:100] if conversation_history else None}")
    if conversation_messages:
        logger.info(f"[API] ✓ Using conversation messages array ({len(conversation_messages)} messages)")
        for i, msg in enumerate(conversation_messages[-2:], 1):
            logger.info(f"[API]   Message {i}: {msg.get('role', 'unknown')} - {msg.get('content', '')[:80]}")
    elif conversation_history:
        logger.info(f"[API] Using conversation history string ({len(conversation_history)} chars)")
    else:
        logger.info("[API] No conversation context provided")
    try:
        logger.debug("Getting RAG pipeline instance...")
        pipeline = get_rag_pipeline()
        logger.debug("Calling pipeline.answer_question...")
        response = pipeline.answer_question(user_query, conversation_history=conversation_history, conversation_messages=conversation_messages)
        
        logger.debug(f"Pipeline returned {len(response.sources)} sources")
        
        # Convert to dictionary
        return {
            "answer": response.answer,
            "sources": [
                {
                    "source_file": s.source_file,
                    "source_url": s.source_url,  # Include the actual .php URL
                    "similarity_score": s.similarity_score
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

