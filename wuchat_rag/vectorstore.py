"""Vector store implementation using Chroma for document embeddings and retrieval.

Provides functions to build the index, refresh it, and retrieve relevant chunks.
"""

import logging
from collections import defaultdict
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any, Union
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False
    chromadb = None  # type: ignore

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    SentenceTransformer = None  # type: ignore

try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False
    BM25Okapi = None  # type: ignore

from .config import settings
from .ingest import DocumentChunk, load_documents_from_folder

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """Wrapper around sentence-transformers for local embeddings.
    
    Automatically downloads models from Hugging Face if not cached locally.
    Supports any sentence-transformers model or compatible Hugging Face model.
    """
    
    def __init__(self, model_name: str, device: str = "cpu"):
        """Initialize embedding model.
        
        Args:
            model_name: Name of sentence-transformers model from Hugging Face
                       (e.g., "sentence-transformers/all-MiniLM-L6-v2" or 
                       any Hugging Face model identifier)
            device: "cpu" or "cuda"
        
        Raises:
            ImportError: If sentence-transformers is not installed
            OSError: If model download fails
        """
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "sentence-transformers is required. Install with: "
                "pip install sentence-transformers"
            )
        
        logger.info(f"Loading embedding model from Hugging Face: {model_name}")
        logger.info(f"Device: {device} (model will be downloaded if not cached)")
        
        try:
            # SentenceTransformer automatically downloads from Hugging Face
            # if the model is not already cached locally
            # It will show download progress automatically
            self.model = SentenceTransformer(
                model_name, 
                device=device,
                trust_remote_code=False  # Security: don't execute arbitrary code
            )
            self.model_name = model_name
            logger.info(f"✓ Successfully loaded embedding model: {model_name}")
            
            # Detect if this is a BGE model (benefits from instruction prefixes)
            self.is_bge_model = "bge" in model_name.lower()
            
            # Log model info
            if hasattr(self.model, 'get_sentence_embedding_dimension'):
                dim = self.model.get_sentence_embedding_dimension()
                logger.info(f"  Model dimension: {dim}")
                if self.is_bge_model:
                    logger.info(f"  BGE model detected - will use instruction prefixes for optimal performance")
        except Exception as e:
            logger.error(f"Failed to load embedding model '{model_name}': {e}")
            logger.error(
                f"Make sure the model name is correct and accessible on Hugging Face. "
                f"Model name should be in format: 'sentence-transformers/MODEL_NAME' or "
                f"a valid Hugging Face model identifier."
            )
            raise
    
    def embed(self, texts: List[str], batch_size: int = 32, is_query: bool = False) -> List[List[float]]:
        """Generate embeddings for a list of texts with batching for memory efficiency.
        
        Supports both sequential (default) and parallel batch processing for faster embedding
        when processing large document sets. Automatically applies instruction prefixes for
        BGE models to distinguish queries from documents.
        
        Args:
            texts: List of text strings to embed
            batch_size: Number of texts to process in each batch (default: 32)
                       Reduce if running out of memory, increase for faster processing
            is_query: If True, applies query prefix (for BGE models). If False, applies content prefix.
                     Default: False (for document content)
            
        Returns:
            List of embedding vectors (each is a list of floats)
        """
        if not texts:
            return []
        
        # Apply instruction prefixes for BGE models
        if self.is_bge_model:
            prefix = settings.EMBEDDING_QUERY_PREFIX if is_query else settings.EMBEDDING_CONTENT_PREFIX
            if prefix:
                texts = [f"{prefix}{text}" for text in texts]
        
        # Check if parallel processing is enabled
        if settings.ENABLE_PARALLEL_EMBEDDING:
            return self._embed_parallel(texts, batch_size)
        else:
            return self._embed_sequential(texts, batch_size)
    
    def _embed_sequential(self, texts: List[str], batch_size: int) -> List[List[float]]:
        """Generate embeddings sequentially (one batch at a time).
        
        Args:
            texts: List of text strings to embed
            batch_size: Number of texts per batch
            
        Returns:
            List of embedding vectors
        """
        all_embeddings = []
        total_batches = (len(texts) + batch_size - 1) // batch_size
        
        logger.info(f"Generating embeddings for {len(texts)} texts in {total_batches} batches (batch_size={batch_size}, sequential)")
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_num = (i // batch_size) + 1
            logger.debug(f"Processing embedding batch {batch_num}/{total_batches} ({len(batch)} texts)")
            
            try:
                batch_embeddings = self.model.encode(batch, show_progress_bar=False)
                # Convert numpy array to list of lists
                all_embeddings.extend([emb.tolist() for emb in batch_embeddings])
            except Exception as e:
                logger.error(f"Error generating embeddings for batch {batch_num}: {e}")
                raise
        
        logger.info(f"✓ Generated {len(all_embeddings)} embeddings successfully")
        return all_embeddings
    
    def _embed_parallel(self, texts: List[str], batch_size: int) -> List[List[float]]:
        """Generate embeddings in parallel (multiple batches simultaneously).
        
        Uses ThreadPoolExecutor to process multiple batches concurrently for faster
        embedding generation, especially useful for large document sets.
        
        Args:
            texts: List of text strings to embed
            batch_size: Number of texts per batch
            
        Returns:
            List of embedding vectors
        """
        # Split texts into batches
        batches = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]
        total_batches = len(batches)
        max_workers = settings.EMBEDDING_PARALLEL_WORKERS
        
        logger.info(f"Generating embeddings for {len(texts)} texts in {total_batches} batches "
                   f"(batch_size={batch_size}, parallel with {max_workers} workers)")
        
        # Pre-allocate list to maintain order (use list of None, will be replaced)
        all_embeddings: List[Optional[List[float]]] = [None] * len(texts)
        
        def encode_batch(batch_idx: int, batch: List[str]) -> Tuple[int, List[List[float]]]:
            """Encode a single batch and return its index and embeddings."""
            try:
                batch_embeddings = self.model.encode(batch, show_progress_bar=False)
                # Convert numpy array to list of lists
                return batch_idx, [emb.tolist() for emb in batch_embeddings]
            except Exception as e:
                logger.error(f"Error generating embeddings for batch {batch_idx + 1}: {e}")
                raise
        
        # Process batches in parallel
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all batches to thread pool
            future_to_batch = {
                executor.submit(encode_batch, idx, batch): idx
                for idx, batch in enumerate(batches)
            }
            
            # Collect results as they complete (maintain order)
            completed = 0
            for future in as_completed(future_to_batch):
                batch_idx, batch_embeddings = future.result()
                start_idx = batch_idx * batch_size
                end_idx = start_idx + len(batch_embeddings)
                all_embeddings[start_idx:end_idx] = batch_embeddings
                completed += 1
                logger.debug(f"Completed batch {batch_idx + 1}/{total_batches} ({completed}/{total_batches} total)")
        
        # Remove any None values (shouldn't happen, but safety check)
        all_embeddings = [emb for emb in all_embeddings if emb is not None]
        
        logger.info(f"✓ Generated {len(all_embeddings)} embeddings successfully (parallel processing)")
        return all_embeddings


class ChromaVectorStore:
    """Vector store implementation using Chroma."""
    
    def __init__(self, persist_directory: Path, collection_name: str = "wuchat_docs"):
        """Initialize Chroma vector store.
        
        Args:
            persist_directory: Directory to persist Chroma database
            collection_name: Name of the Chroma collection
        """
        if not CHROMA_AVAILABLE:
            raise ImportError(
                "chromadb is required. Install with: pip install chromadb"
            )
        
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        
        # Initialize Chroma client with persistence
        self.client = chromadb.PersistentClient(
            path=str(persist_directory),
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "WuChat RAG document embeddings"}
        )
        
        # BM25 index for keyword search (initialized lazily)
        self._bm25_index: Optional[BM25Okapi] = None
        self._bm25_chunk_texts: List[str] = []
        self._bm25_chunk_ids: List[str] = []
        self._bm25_chunk_metadatas: List[Dict[str, Any]] = []
        
        # Track when BM25 index was last updated (to avoid frequent rebuilds)
        self._bm25_last_update_count: int = 0
        
        # Build BM25 index if collection has documents
        if self.collection.count() > 0:
            self._update_bm25_index()
            self._bm25_last_update_count = self.collection.count()
        
        logger.info(f"Initialized Chroma vector store at {persist_directory}")
    
    def add_chunks(
        self,
        chunks: List[DocumentChunk],
        embeddings: List[List[float]]
    ) -> None:
        """Add document chunks with embeddings to the vector store.
        
        Args:
            chunks: List of document chunks
            embeddings: List of embedding vectors (one per chunk)
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings")
        
        if not chunks:
            return
        
        # Prepare data for Chroma
        ids = [f"{chunk.source_file}_{chunk.chunk_index}" for chunk in chunks]
        texts = [chunk.text for chunk in chunks]
        metadatas = [
            {
                "source_file": chunk.source_file,
                "chunk_index": chunk.chunk_index,
                "page_number": chunk.page_number if chunk.page_number else "",
                "start_char": chunk.start_char if chunk.start_char else "",
                "end_char": chunk.end_char if chunk.end_char else "",
                "headings": ",".join(chunk.headings) if chunk.headings else "",  # Store headings as comma-separated string
            }
            for chunk in chunks
        ]
        
        # Add to collection with retry logic in case collection reference becomes stale
        try:
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas
            )
        except Exception as e:
            # If collection doesn't exist or reference is stale, refresh it and retry
            error_str = str(e)
            error_type = type(e).__name__
            if "does not exist" in error_str or "NotFoundError" in error_type or "Collection" in error_str:
                logger.warning(f"Collection reference stale (error: {error_type}), refreshing collection and retrying...")
                # Refresh collection reference
                try:
                    self.collection = self.client.get_or_create_collection(
                        name=self.collection_name,
                        metadata={"description": "WuChat RAG document embeddings"}
                    )
                    # Retry the add operation
                    self.collection.add(
                        ids=ids,
                        embeddings=embeddings,
                        documents=texts,
                        metadatas=metadatas
                    )
                    logger.info(f"Successfully added {len(chunks)} chunks after refreshing collection reference")
                except Exception as retry_error:
                    logger.error(f"Failed to add chunks even after refreshing collection: {retry_error}", exc_info=True)
                    raise
            else:
                # Re-raise if it's a different error
                logger.error(f"Unexpected error adding chunks to collection: {e}", exc_info=True)
                raise
        
        # Update BM25 index less frequently to avoid collection reference issues
        # Only update every 10 batches (1000 chunks) or when explicitly requested
        # This reduces the number of expensive collection.get() calls that can cause
        # collection reference to become stale during rapid batch processing
        current_count = self.collection.count()
        chunks_since_last_update = current_count - self._bm25_last_update_count
        
        # Update BM25 index every 1000 chunks or if it's the first batch
        if chunks_since_last_update >= 1000 or self._bm25_last_update_count == 0:
            try:
                self._update_bm25_index()
                self._bm25_last_update_count = current_count
            except Exception as e:
                # Don't fail the entire batch if BM25 update fails
                logger.warning(f"Failed to update BM25 index (non-critical): {e}")
        
        logger.info(f"Added {len(chunks)} chunks to vector store")
    
    def _update_bm25_index(self) -> None:
        """Update or rebuild the BM25 index from current collection."""
        if not BM25_AVAILABLE:
            logger.warning("rank-bm25 not available, skipping BM25 index update")
            return
        
        try:
            # Get all documents from collection
            all_results = self.collection.get()
            
            if not all_results["documents"]:
                self._bm25_index = None
                self._bm25_chunk_texts = []
                self._bm25_chunk_ids = []
                self._bm25_chunk_metadatas = []
                return
            
            # Tokenize documents for BM25
            tokenized_docs = []
            chunk_texts = []
            chunk_ids = []
            chunk_metadatas = []
            
            for i, doc in enumerate(all_results["documents"]):
                # Simple tokenization (split on whitespace and lowercase)
                tokens = doc.lower().split()
                tokenized_docs.append(tokens)
                chunk_texts.append(doc)
                chunk_ids.append(all_results["ids"][i])
                # Store metadata for each chunk
                chunk_metadatas.append(
                    all_results["metadatas"][i] if all_results["metadatas"] and i < len(all_results["metadatas"]) else {}
                )
            
            # Build BM25 index
            self._bm25_index = BM25Okapi(tokenized_docs)
            self._bm25_chunk_texts = chunk_texts
            self._bm25_chunk_ids = chunk_ids
            self._bm25_chunk_metadatas = chunk_metadatas
            
            logger.debug(f"Updated BM25 index with {len(chunk_texts)} chunks")
        except Exception as e:
            logger.warning(f"Failed to update BM25 index: {e}")
            self._bm25_index = None
    
    def _bm25_search(
        self,
        query: str,
        k: int = 10
    ) -> List[Tuple[str, float, Dict[str, Any], str]]:
        """Perform BM25 keyword search.
        
        Args:
            query: Search query string
            k: Number of results to return
            
        Returns:
            List of tuples (chunk_id, bm25_score, metadata, document_text)
        """
        if not BM25_AVAILABLE or not self._bm25_index:
            return []
        
        try:
            # Tokenize query and filter stop words (same logic as extract_keywords_from_query)
            import re
            stop_words = {
                'is', 'are', 'was', 'were', 'be', 'been', 'being',
                'have', 'has', 'had', 'having', 'do', 'does', 'did', 'done',
                'will', 'would', 'could', 'should', 'may', 'might', 'must',
                'can', 'cannot', 'the', 'a', 'an', 'and', 'or', 'but', 'if',
                'in', 'on', 'at', 'to', 'for', 'of', 'with', 'from', 'by',
                'as', 'about', 'into', 'through', 'during', 'including',
                'this', 'that', 'these', 'those', 'it', 'its', 'they', 'them',
                'what', 'which', 'who', 'where', 'when', 'why', 'how',
                'i', 'you', 'he', 'she', 'we', 'us'
            }
            # Extract words and filter stop words
            words = re.findall(r'\b[a-z]+\b', query.lower())
            query_tokens = [w for w in words if w not in stop_words and len(w) > 2]
            
            if not query_tokens:
                # If all words are stop words, use original query
                query_tokens = query.lower().split()
            
            # Get BM25 scores
            scores = self._bm25_index.get_scores(query_tokens)
            
            # Create list of (chunk_id, score, metadata, document_text) tuples
            results = []
            for i, chunk_id in enumerate(self._bm25_chunk_ids):
                score = scores[i]
                if score > 0:  # Only include chunks with non-zero scores
                    metadata = self._bm25_chunk_metadatas[i] if i < len(self._bm25_chunk_metadatas) else {}
                    document_text = self._bm25_chunk_texts[i] if i < len(self._bm25_chunk_texts) else ""
                    results.append((chunk_id, score, metadata, document_text))
            
            # Sort by score (descending) and return top k
            results.sort(key=lambda x: x[1], reverse=True)
            results = results[:k]
            
            logger.debug(f"BM25 search returned {len(results)} results for query: {query[:50]}")
            return results
        except Exception as e:
            logger.warning(f"BM25 search failed: {e}")
            return []
    
    def retrieve(
        self,
        query_embedding: List[float],
        k: int = 5,
        score_threshold: float = 0.3,
        query_text: Optional[str] = None,
        use_bm25: bool = True,
        precomputed_bm25_results: Optional[List[Tuple[str, float, Dict[str, Any], str]]] = None
    ) -> List[Tuple[DocumentChunk, float]]:
        """Retrieve most relevant chunks using hybrid semantic + BM25 search.
        
        Args:
            query_embedding: Query embedding vector for semantic search
            k: Maximum number of results to return
            score_threshold: Minimum similarity score (0-1)
            query_text: Original query text for BM25 keyword search
            use_bm25: Whether to use BM25 hybrid search (default: True)
            
        Returns:
            List of tuples (DocumentChunk, combined_score), sorted by relevance
        """
        if self.collection.count() == 0:
            logger.warning("Vector store is empty")
            return []
        
        # Strategy 1: Semantic search
        # Retrieve k chunks (not k * 2) to reduce over-retrieval
        # Multiple queries will provide enough diversity, and RRF will combine them
        semantic_results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(k, self.collection.count())  # Retrieve exactly k chunks
        )
        
        # Build semantic scores map
        semantic_scores: Dict[str, float] = {}
        chunk_data: Dict[str, Dict[str, Any]] = {}
        
        if semantic_results["ids"] and semantic_results["ids"][0]:
            logger.debug(f"Semantic search retrieved {len(semantic_results['ids'][0])} chunks")
            for i, chunk_id in enumerate(semantic_results["ids"][0]):
                distance = semantic_results["distances"][0][i] if semantic_results["distances"] else 1.0
                similarity = max(0.0, 1.0 - distance)
                
                if similarity >= score_threshold:
                    metadata = semantic_results["metadatas"][0][i] if semantic_results["metadatas"] else {}
                    source_file = metadata.get("source_file", "unknown")
                    chunk_index = metadata.get("chunk_index", 0)
                    semantic_scores[chunk_id] = similarity
                    chunk_data[chunk_id] = {
                        "metadata": metadata,
                        "document": semantic_results["documents"][0][i] if semantic_results["documents"] else ""
                    }
                    logger.debug(f"  [Semantic] Chunk {chunk_id}: {source_file} (chunk {chunk_index}) - similarity: {similarity:.4f}")
                else:
                    metadata = semantic_results["metadatas"][0][i] if semantic_results["metadatas"] else {}
                    source_file = metadata.get("source_file", "unknown")
                    logger.debug(f"  [Semantic] Chunk {chunk_id}: {source_file} - similarity: {similarity:.4f} (below threshold {score_threshold})")
        
        # Strategy 2: BM25 keyword search (if enabled and query text provided)
        # Use pre-computed BM25 results if provided (to avoid running BM25 multiple times)
        bm25_scores: Dict[str, float] = {}
        if use_bm25 and query_text and BM25_AVAILABLE:
            if precomputed_bm25_results is not None:
                # Use pre-computed BM25 results (already computed once)
                bm25_results = precomputed_bm25_results
            else:
                # Compute BM25 results (fallback if not pre-computed)
                # Use k (not k * 2) to reduce over-retrieval
                bm25_results = self._bm25_search(query_text, k=k)
            
            # Normalize BM25 scores to 0-1 range and add chunk data to chunk_data
            if bm25_results:
                logger.debug(f"BM25 search retrieved {len(bm25_results)} chunks")
                max_bm25 = max(score for _, score, _, _ in bm25_results) if bm25_results else 1.0
                if max_bm25 > 0:
                    for chunk_id, score, metadata, document_text in bm25_results:
                        normalized_score = score / max_bm25  # Normalize to 0-1
                        bm25_scores[chunk_id] = normalized_score
                        source_file = metadata.get("source_file", "unknown") if metadata else "unknown"
                        chunk_index = metadata.get("chunk_index", 0) if metadata else 0
                        logger.debug(f"  [BM25] Chunk {chunk_id}: {source_file} (chunk {chunk_index}) - raw_score: {score:.4f}, normalized: {normalized_score:.4f}")
                        # Add chunk data to chunk_data dictionary (so we don't need to fetch later)
                        if chunk_id not in chunk_data:
                            chunk_data[chunk_id] = {
                                "metadata": metadata,
                                "document": document_text
                            }
        
        # Combine results: get all unique chunk IDs
        all_chunk_ids = set(semantic_scores.keys()) | set(bm25_scores.keys())
        
        # Combine scores with weighted average
        combined_chunks: List[Tuple[DocumentChunk, float]] = []
        
        for chunk_id in all_chunk_ids:
            semantic_score = semantic_scores.get(chunk_id, 0.0)
            bm25_score = bm25_scores.get(chunk_id, 0.0)
            
            # Weighted combination: 60% semantic, 40% BM25 (balance semantic understanding with keyword matching)
            # Semantic search captures meaning better, BM25 helps with exact keyword matches
            if bm25_score > 0:
                combined_score = (
                    settings.HYBRID_SEARCH_SEMANTIC_WEIGHT * semantic_score +
                    settings.HYBRID_SEARCH_BM25_WEIGHT * bm25_score
                )
            else:
                combined_score = semantic_score  # Use semantic only if no BM25 match
            
            # Only include if above threshold
            if combined_score >= score_threshold:
                data = chunk_data.get(chunk_id)
                if not data:
                    # Need to fetch from collection
                    try:
                        result = self.collection.get(ids=[chunk_id])
                        if result["documents"]:
                            data = {
                                "metadata": result["metadatas"][0] if result["metadatas"] else {},
                                "document": result["documents"][0]
                            }
                    except Exception as e:
                        logger.warning(f"Failed to fetch chunk {chunk_id}: {e}")
                        continue
                
                if data:
                    chunk = DocumentChunk(
                        text=data["document"],
                        source_file=data["metadata"].get("source_file", "unknown"),
                        chunk_index=data["metadata"].get("chunk_index", 0),
                        page_number=data["metadata"].get("page_number") or None,
                        start_char=data["metadata"].get("start_char") or None,
                        end_char=data["metadata"].get("end_char") or None,
                    )
                    combined_chunks.append((chunk, combined_score))
        
        # Sort by combined score (descending)
        combined_chunks.sort(key=lambda x: x[1], reverse=True)
        
        # Limit to top k results
        combined_chunks = combined_chunks[:k]
        
        logger.debug(
            f"Hybrid retrieval: {len(combined_chunks)} chunks "
            f"(semantic: {len(semantic_scores)}, BM25: {len(bm25_scores)})"
        )
        return combined_chunks
    
    def clear(self) -> None:
        """Clear all documents from the vector store."""
        try:
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "WuChat RAG document embeddings"}
            )
            # Clear BM25 index
            self._bm25_index = None
            self._bm25_chunk_texts = []
            self._bm25_chunk_ids = []
            self._bm25_chunk_metadatas = []
            logger.info("Cleared vector store")
        except Exception as e:
            logger.error(f"Error clearing vector store: {e}")
            raise
    
    def count(self) -> int:
        """Get number of chunks in the vector store."""
        try:
            return self.collection.count()
        except Exception as e:
            # If collection reference is stale, refresh it and retry
            error_str = str(e)
            error_type = type(e).__name__
            if "does not exist" in error_str or "NotFoundError" in error_type or "Collection" in error_str:
                logger.debug(f"Collection reference stale in count(), refreshing: {error_type}")
                # Refresh collection reference
                self.collection = self.client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"description": "WuChat RAG document embeddings"}
                )
                # Retry the count operation
                return self.collection.count()
            else:
                # Re-raise if it's a different error
                raise
    
    def get_chunk_by_index(
        self,
        source_file: str,
        chunk_index: int
    ) -> Optional[DocumentChunk]:
        """Get a specific chunk by source file and chunk index.
        
        Args:
            source_file: Source file name
            chunk_index: Chunk index within the document
            
        Returns:
            DocumentChunk if found, None otherwise
        """
        try:
            # Use the same ID format as when chunks are added
            chunk_id = f"{source_file}_{chunk_index}"
            results = self.collection.get(ids=[chunk_id])
            
            if results["documents"] and len(results["documents"]) > 0:
                metadata = results["metadatas"][0] if results["metadatas"] else {}
                return DocumentChunk(
                    text=results["documents"][0],
                    source_file=metadata.get("source_file", source_file),
                    chunk_index=metadata.get("chunk_index", chunk_index),
                    page_number=metadata.get("page_number") or None,
                    start_char=metadata.get("start_char") or None,
                    end_char=metadata.get("end_char") or None,
                )
            return None
        except Exception as e:
            logger.debug(f"Chunk {chunk_index} from {source_file} not found: {e}")
            return None


def build_index(
    docs_folder: Optional[Path] = None,
    force_rebuild: bool = False
) -> Tuple[ChromaVectorStore, EmbeddingModel]:
    """Build or refresh the vector store index.
    
    Args:
        docs_folder: Optional override for docs folder
        force_rebuild: If True, clear existing index before rebuilding
        
    Returns:
        Tuple of (vector_store, embedding_model) instances
    """
    # Initialize embedding model
    embedding_model = EmbeddingModel(
        model_name=settings.EMBEDDING_MODEL_NAME,
        device=settings.EMBEDDING_DEVICE
    )
    
    # Initialize vector store
    vector_store = ChromaVectorStore(
        persist_directory=settings.CHROMA_PERSIST_DIR,
        collection_name="wuchat_docs"
    )
    
    # Check if rebuild is needed
    if force_rebuild:
        logger.info("Force rebuild requested, clearing existing index")
        vector_store.clear()
    
    # Check if index already exists and has data
    existing_count = vector_store.count()
    if existing_count > 0 and not force_rebuild:
        logger.info(f"Index already exists with {existing_count} chunks, skipping rebuild. Use force_rebuild=True to rebuild")
        return vector_store, embedding_model
    
    # Only load documents and build index if index is empty or force rebuild
    logger.info("Index is empty or force rebuild requested, building index...")
    chunks = load_documents_from_folder(docs_folder)
    
    if not chunks:
        logger.warning("No chunks to index")
        return vector_store, embedding_model
    
    # Count unique source files for validation
    source_file_counts = defaultdict(int)
    for chunk in chunks:
        source_file_counts[chunk.source_file] += 1
    expected_file_count = len(source_file_counts)
    logger.info(f"Found {expected_file_count} unique source files with {len(chunks)} total chunks to index")
    
    # Generate embeddings and add in batches to avoid memory issues
    logger.info(f"Generating embeddings for {len(chunks)} chunks in batches...")
    
    # Process in batches to avoid memory issues with large document sets
    batch_size = settings.CHUNK_BATCH_SIZE  # Process chunks in batches
    embedding_batch_size = settings.EMBEDDING_BATCH_SIZE  # Use configurable embedding batch size
    total_batches = (len(chunks) + batch_size - 1) // batch_size
    
    # Track progress and errors
    successful_batches = 0
    failed_batches = []
    chunks_indexed = 0
    
    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i:i + batch_size]
        batch_num = (i // batch_size) + 1
        
        # Log progress more frequently
        if batch_num % 5 == 0 or batch_num == total_batches or batch_num == 1:
            progress_pct = (batch_num / total_batches) * 100
            logger.info(f"Processing batch {batch_num}/{total_batches} ({progress_pct:.1f}% complete, {len(batch_chunks)} chunks in this batch)...")
        
        try:
            texts = [chunk.text for chunk in batch_chunks]
            embeddings = embedding_model.embed(texts, batch_size=embedding_batch_size)
            vector_store.add_chunks(batch_chunks, embeddings)
            successful_batches += 1
            chunks_indexed += len(batch_chunks)
            
            # Log progress every 10 batches
            if batch_num % 10 == 0:
                progress_pct = (batch_num / total_batches) * 100
                logger.info(f"Progress: {batch_num}/{total_batches} batches ({progress_pct:.1f}%), {chunks_indexed}/{len(chunks)} chunks indexed so far...")
        except Exception as e:
            failed_batches.append((batch_num, len(batch_chunks), str(e)))
            logger.error(f"Error processing batch {batch_num}/{total_batches} ({len(batch_chunks)} chunks): {e}", exc_info=True)
            # Continue with next batch instead of stopping
    
    # Final summary
    logger.info(f"Index build complete: {chunks_indexed}/{len(chunks)} chunks indexed ({successful_batches}/{total_batches} batches successful)")
    
    # Update BM25 index one final time to ensure it's complete
    if chunks_indexed > 0:
        try:
            logger.info("Building final BM25 index...")
            vector_store._update_bm25_index()
            vector_store._bm25_last_update_count = vector_store.collection.count()
            logger.info("✓ BM25 index built successfully")
        except Exception as e:
            logger.warning(f"Failed to build final BM25 index (non-critical): {e}")
    
    if failed_batches:
        logger.warning(f"Failed to index {len(failed_batches)} batches: {failed_batches}")
    
    # Note: Validation is skipped here - it will be done during refresh_index if needed
    # This avoids expensive validation after every rebuild (especially for large indexes)
    logger.info(f"Index build complete: {chunks_indexed} chunks indexed from {expected_file_count} source files")
    
    return vector_store, embedding_model


def refresh_index_if_needed(
    vector_store: ChromaVectorStore,
    embedding_model: EmbeddingModel
) -> None:
    """Refresh index if documents have changed (simple check by count).
    
    Args:
        vector_store: Existing vector store instance
        embedding_model: Existing embedding model instance
        
    Note: This is a simple implementation. A production system would check
    file modification times or use a hash-based approach.
    """
    current_chunks = load_documents_from_folder()
    
    # Simple heuristic: if chunk count differs significantly, rebuild
    if vector_store.count() == 0:
        logger.info("Index is empty, rebuilding...")
        texts = [chunk.text for chunk in current_chunks]
        embeddings = embedding_model.embed(texts)
        vector_store.clear()
        vector_store.add_chunks(current_chunks, embeddings)
    elif abs(len(current_chunks) - vector_store.count()) > len(current_chunks) * 0.1:
        logger.info("Document count changed significantly, rebuilding index...")
        texts = [chunk.text for chunk in current_chunks]
        embeddings = embedding_model.embed(texts)
        vector_store.clear()
        vector_store.add_chunks(current_chunks, embeddings)

