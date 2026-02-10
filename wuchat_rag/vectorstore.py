"""Vector store implementation using Qdrant for document embeddings and retrieval.

Provides functions to build the index, refresh it, and retrieve relevant chunks.
Migrated from ChromaDB to Qdrant for better performance and scalability.
"""

import logging
import uuid
from collections import defaultdict
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any, Union
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from qdrant_client import QdrantClient, models
    from qdrant_client.models import (
        Distance, VectorParams, PointStruct, Filter, FieldCondition,
        MatchValue, SearchRequest, ScoredPoint
    )
    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False
    QdrantClient = None  # type: ignore
    models = None  # type: ignore

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    SentenceTransformer = None  # type: ignore

try:
    from fastembed import SparseTextEmbedding
    FASTEMBED_AVAILABLE = True
except ImportError:
    FASTEMBED_AVAILABLE = False
    SparseTextEmbedding = None  # type: ignore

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


class QdrantVectorStore:
    """Vector store implementation using Qdrant."""

    def __init__(self, host: str = "localhost", port: int = 6333, collection_name: str = "wuchat_docs", api_key: Optional[str] = None):
        """Initialize Qdrant vector store.

        Args:
            host: Qdrant server host (default: "localhost")
            port: Qdrant HTTP port (default: 6333)
            collection_name: Name of the Qdrant collection
            api_key: Optional API key for Qdrant Cloud
        """
        if not QDRANT_AVAILABLE:
            raise ImportError(
                "qdrant-client is required. Install with: pip install qdrant-client"
            )

        self.host = host
        self.port = port
        self.collection_name = collection_name

        # Initialize Qdrant client
        self.client = QdrantClient(
            host=host,
            port=port,
            api_key=api_key,
            timeout=60  # 60 second timeout for large operations
        )

        # Initialize sparse encoder for native Qdrant hybrid search
        self._sparse_encoder = None
        if FASTEMBED_AVAILABLE:
            try:
                sparse_model = settings.SPARSE_MODEL_NAME
                self._sparse_encoder = SparseTextEmbedding(model_name=sparse_model)
                logger.info(f"Initialized FastEmbed sparse encoder ({sparse_model})")
            except Exception as e:
                logger.warning(f"Failed to initialize sparse encoder: {e}")

        logger.info(f"Initialized Qdrant vector store at {host}:{port}")

        # Note: Collection creation is deferred to build_index() to know embedding dimension

    def _ensure_collection_exists(self, vector_size: int) -> None:
        """Ensure collection exists with correct vector size and sparse vector support.

        Args:
            vector_size: Dimension of embedding vectors (e.g., 768 for BGE-base)
        """
        try:
            # Check if collection exists
            collections = self.client.get_collections().collections
            collection_names = [col.name for col in collections]

            if self.collection_name not in collection_names:
                logger.info(f"Creating Qdrant collection '{self.collection_name}' with dense ({vector_size}d) and sparse vectors")
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config={
                        "dense": VectorParams(
                            size=vector_size,
                            distance=Distance.COSINE
                        )
                    },
                    sparse_vectors_config={
                        "sparse": models.SparseVectorParams()
                    }
                )
                logger.info(f"✓ Created collection '{self.collection_name}' with hybrid vector support")
            else:
                logger.debug(f"Collection '{self.collection_name}' already exists")
        except Exception as e:
            logger.error(f"Failed to create/check collection: {e}")
            raise

    def add_chunks(
        self,
        chunks: List[DocumentChunk],
        embeddings: List[List[float]]
    ) -> None:
        """Add document chunks with dense and sparse embeddings to the vector store.

        Args:
            chunks: List of document chunks
            embeddings: List of dense embedding vectors (one per chunk)
        """
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings")

        if not chunks:
            return

        # Ensure collection exists (using first embedding's dimension)
        if embeddings:
            self._ensure_collection_exists(vector_size=len(embeddings[0]))

        # Generate sparse embeddings if encoder available
        sparse_embeddings = None
        if self._sparse_encoder:
            try:
                texts = [chunk.text for chunk in chunks]
                sparse_embeddings = list(self._sparse_encoder.embed(texts))
                logger.debug(f"Generated {len(sparse_embeddings)} sparse embeddings")
            except Exception as e:
                logger.warning(f"Failed to generate sparse embeddings: {e}")
                sparse_embeddings = None

        # Prepare points for Qdrant
        from .utils import extract_source_url

        points = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            # Extract source URL from chunk text for metadata
            source_url = extract_source_url(chunk.text)

            # Generate deterministic UUID from string ID for Qdrant compatibility
            string_id = f"{chunk.source_file}_{chunk.chunk_index}"
            point_uuid = str(uuid.uuid5(uuid.NAMESPACE_DNS, string_id))

            # Build vector dict with named vectors (dense + optional sparse)
            vector_dict = {"dense": embedding}
            if sparse_embeddings and i < len(sparse_embeddings):
                sparse_emb = sparse_embeddings[i]
                vector_dict["sparse"] = models.SparseVector(
                    indices=sparse_emb.indices.tolist(),
                    values=sparse_emb.values.tolist()
                )

            point = PointStruct(
                id=point_uuid,
                vector=vector_dict,
                payload={
                    "text": chunk.text,
                    "source_file": chunk.source_file,
                    "source_url": source_url if source_url else "",  # KEY: Store URL for updates!
                    "chunk_index": chunk.chunk_index,
                    "page_number": chunk.page_number if chunk.page_number else "",
                    "start_char": chunk.start_char if chunk.start_char else "",
                    "end_char": chunk.end_char if chunk.end_char else "",
                    "headings": ",".join(chunk.headings) if chunk.headings else "",
                    "content_hash": chunk.content_hash if chunk.content_hash else "",  # SHA256 for incremental sync
                    "file_path": chunk.file_path if chunk.file_path else "",  # Relative path from docs root
                }
            )
            points.append(point)

        # Upsert points (idempotent - will update if ID exists)
        try:
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            vector_type = "dense+sparse" if sparse_embeddings else "dense-only"
            logger.info(f"Added {len(chunks)} chunks to Qdrant vector store ({vector_type})")

        except Exception as e:
            logger.error(f"Failed to add chunks to Qdrant: {e}")
            raise

    def retrieve(
        self,
        query_embedding: List[float],
        k: int = 5,
        score_threshold: float = 0.3,
        query_text: Optional[str] = None,
        use_hybrid: bool = True
    ) -> List[Tuple[DocumentChunk, float]]:
        """Retrieve most relevant chunks using native Qdrant hybrid search with RRF fusion.

        Uses Qdrant's prefetch + fusion API to combine dense (semantic) and sparse (BM25)
        vector search in a single query, reducing latency compared to separate searches.

        Args:
            query_embedding: Query embedding vector for semantic search
            k: Maximum number of results to return
            score_threshold: Minimum similarity score (0-1)
            query_text: Original query text for sparse/BM25 search
            use_hybrid: Whether to use hybrid search (default: True)

        Returns:
            List of tuples (DocumentChunk, combined_score), sorted by relevance
        """
        if self.count() == 0:
            logger.warning("Vector store is empty")
            return []

        # Decide search strategy based on sparse encoder availability
        use_native_hybrid = use_hybrid and query_text and self._sparse_encoder

        try:
            if use_native_hybrid:
                # Generate sparse query embedding
                sparse_query = list(self._sparse_encoder.embed([query_text]))[0]

                # Native Qdrant hybrid search with RRF (Reciprocal Rank Fusion)
                response = self.client.query_points(
                    collection_name=self.collection_name,
                    prefetch=[
                        models.Prefetch(
                            query=query_embedding,
                            using="dense",
                            limit=k
                        ),
                        models.Prefetch(
                            query=models.SparseVector(
                                indices=sparse_query.indices.tolist(),
                                values=sparse_query.values.tolist()
                            ),
                            using="sparse",
                            limit=k
                        ),
                    ],
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=k,
                    with_payload=True
                )
                logger.debug(f"Native hybrid search (RRF fusion) retrieved {len(response.points)} chunks")
            else:
                # Dense-only fallback (for collections without sparse vectors or when hybrid disabled)
                response = self.client.query_points(
                    collection_name=self.collection_name,
                    query=query_embedding,
                    using="dense",
                    limit=k,
                    with_payload=True
                )
                logger.debug(f"Dense-only search retrieved {len(response.points)} chunks")

        except Exception as e:
            # Fallback to simple query if prefetch fails (e.g., old collection without named vectors)
            logger.warning(f"Hybrid search failed, falling back to simple dense search: {e}")
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=query_embedding,
                limit=k,
                with_payload=True
            )

        # Convert results to DocumentChunk format
        results: List[Tuple[DocumentChunk, float]] = []
        for point in response.points:
            if point.score >= score_threshold:
                payload = point.payload
                chunk = DocumentChunk(
                    text=payload.get("text", ""),
                    source_file=payload.get("source_file", "unknown"),
                    chunk_index=payload.get("chunk_index", 0),
                    page_number=payload.get("page_number") or None,
                    start_char=payload.get("start_char") or None,
                    end_char=payload.get("end_char") or None,
                )
                results.append((chunk, point.score))
                logger.debug(
                    f"  [{point.score:.4f}] {payload.get('source_file', 'unknown')} "
                    f"(chunk {payload.get('chunk_index', 0)})"
                )

        logger.debug(f"Hybrid retrieval returned {len(results)} chunks above threshold {score_threshold}")
        return results

    def clear(self) -> None:
        """Clear all documents from the vector store."""
        try:
            # Delete collection and recreate it
            self.client.delete_collection(collection_name=self.collection_name)
            logger.info(f"Deleted collection '{self.collection_name}'")
            # Note: Collection will be recreated automatically when chunks are added
            logger.info("Cleared vector store")
        except Exception as e:
            logger.error(f"Error clearing vector store: {e}")
            raise

    def count(self) -> int:
        """Get number of chunks in the vector store."""
        try:
            collection_info = self.client.get_collection(collection_name=self.collection_name)
            return collection_info.points_count
        except Exception as e:
            # Collection doesn't exist yet
            logger.debug(f"Collection doesn't exist yet or error counting: {e}")
            return 0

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
            # Use the same ID format as when chunks are added (deterministic UUID)
            string_id = f"{source_file}_{chunk_index}"
            chunk_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, string_id))
            result = self.client.retrieve(
                collection_name=self.collection_name,
                ids=[chunk_id],
                with_payload=True
            )

            if result and len(result) > 0:
                point = result[0]
                payload = point.payload
                return DocumentChunk(
                    text=payload.get("text", ""),
                    source_file=payload.get("source_file", source_file),
                    chunk_index=payload.get("chunk_index", chunk_index),
                    page_number=payload.get("page_number") or None,
                    start_char=payload.get("start_char") or None,
                    end_char=payload.get("end_char") or None,
                )
            return None
        except Exception as e:
            logger.debug(f"Chunk {chunk_index} from {source_file} not found: {e}")
            return None

    def delete_by_url(self, source_url: str) -> int:
        """Delete all chunks for a specific source URL.

        This is the key method for incremental updates - delete old chunks by URL
        before re-inserting updated chunks.

        Args:
            source_url: Source URL to delete chunks for

        Returns:
            Number of chunks deleted
        """
        try:
            # First, count how many chunks will be deleted (for logging)
            scroll_result, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=Filter(
                    must=[
                        FieldCondition(
                            key="source_url",
                            match=MatchValue(value=source_url)
                        )
                    ]
                ),
                limit=10000,  # Reasonable limit for counting
                with_payload=False,
                with_vectors=False
            )

            count_before = len(scroll_result)

            if count_before == 0:
                logger.info(f"No chunks found for URL: {source_url}")
                return 0

            # Delete all chunks with this source_url
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="source_url",
                            match=MatchValue(value=source_url)
                        )
                    ]
                )
            )

            logger.info(f"Deleted {count_before} chunks for URL: {source_url}")
            return count_before

        except Exception as e:
            logger.error(f"Failed to delete chunks for URL {source_url}: {e}")
            raise


# Type alias for backward compatibility with ChromaDB code
ChromaVectorStore = QdrantVectorStore


def build_index(
    docs_folder: Optional[Path] = None,
    force_rebuild: bool = False
) -> Tuple[QdrantVectorStore, EmbeddingModel]:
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

    # Initialize Qdrant vector store
    vector_store = QdrantVectorStore(
        host=settings.QDRANT_HOST,
        port=settings.QDRANT_PORT,
        collection_name=settings.QDRANT_COLLECTION_NAME,
        api_key=settings.QDRANT_API_KEY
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

    # Process in batches
    batch_size = settings.CHUNK_BATCH_SIZE
    embedding_batch_size = settings.EMBEDDING_BATCH_SIZE
    total_batches = (len(chunks) + batch_size - 1) // batch_size

    # Track progress and errors
    successful_batches = 0
    failed_batches = []
    chunks_indexed = 0

    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i:i + batch_size]
        batch_num = (i // batch_size) + 1

        # Log progress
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

    if failed_batches:
        logger.warning(f"Failed to index {len(failed_batches)} batches: {failed_batches}")

    logger.info(f"Index build complete: {chunks_indexed} chunks indexed from {expected_file_count} source files")

    return vector_store, embedding_model


def refresh_index_if_needed(
    vector_store: QdrantVectorStore,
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
