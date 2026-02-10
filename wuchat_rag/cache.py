"""Redis caching layer for RAG pipeline.

Implements query-answer caching with both exact match and semantic similarity matching.
This significantly reduces response time for frequently asked questions by skipping
the RAG pipeline and LLM call entirely when a cached answer is available.

Cache Strategy:
1. Exact match: Hash-based lookup for identical queries (sub-millisecond)
2. Semantic match: Embedding similarity for paraphrased queries (requires embedding comparison)

Usage:
    cache = QueryCache(host="localhost", port=6379)

    # Check cache before RAG
    cached = cache.get(query, query_embedding)
    if cached:
        return cached  # Skip RAG pipeline

    # After RAG, store result
    cache.store(query, query_embedding, response_dict)
"""

import hashlib
import json
import logging
import time
from dataclasses import asdict
from typing import Optional, Dict, Any, List

import numpy as np

logger = logging.getLogger(__name__)


class QueryCache:
    """Redis-based query cache with exact and semantic matching.

    Stores query-answer pairs with automatic TTL expiration.
    Supports both exact string matching and semantic similarity matching.

    Attributes:
        client: Redis client instance
        ttl_seconds: Time-to-live for cache entries
        similarity_threshold: Minimum cosine similarity for semantic match (0.0-1.0)
        enabled: Whether caching is enabled (gracefully degrades if Redis unavailable)
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        password: Optional[str] = None,
        db: int = 0,
        ttl_hours: int = 24,
        similarity_threshold: float = 0.85,
        max_semantic_candidates: int = 100,
        enabled: bool = True
    ):
        """Initialize Redis cache connection.

        Args:
            host: Redis server hostname
            port: Redis server port
            password: Optional Redis password
            db: Redis database number
            ttl_hours: Cache entry time-to-live in hours
            similarity_threshold: Minimum cosine similarity for semantic match (0.85 = 85%)
            max_semantic_candidates: Maximum cached queries to check for semantic match
            enabled: Whether to enable caching (set False to disable without code changes)
        """
        self.host = host
        self.port = port
        self.ttl_seconds = ttl_hours * 3600
        self.similarity_threshold = similarity_threshold
        self.max_semantic_candidates = max_semantic_candidates
        self.enabled = enabled
        self.client = None

        if not enabled:
            logger.info("Query cache disabled by configuration")
            return

        try:
            import redis
            self.client = redis.Redis(
                host=host,
                port=port,
                password=password,
                db=db,
                decode_responses=False,  # We handle encoding ourselves for binary embedding data
                socket_connect_timeout=5,
                socket_timeout=5
            )
            # Test connection
            self.client.ping()
            logger.info(f"Query cache connected to Redis at {host}:{port}")
        except ImportError:
            logger.warning("redis package not installed. Query caching disabled. Install with: pip install redis")
            self.client = None
            self.enabled = False
        except Exception as e:
            logger.warning(f"Failed to connect to Redis at {host}:{port}: {e}. Query caching disabled.")
            self.client = None
            self.enabled = False

    def _normalize_query(self, query: str) -> str:
        """Normalize query for consistent hashing.

        Applies lowercase and whitespace normalization to ensure
        "What is the fee?" matches "what is the fee?" and "What  is  the  fee?"

        Args:
            query: Raw query string

        Returns:
            Normalized query string
        """
        return " ".join(query.lower().strip().split())

    def _get_exact_key(self, query: str) -> str:
        """Generate Redis key for exact match lookup.

        Args:
            query: User query (will be normalized)

        Returns:
            Redis key string
        """
        normalized = self._normalize_query(query)
        query_hash = hashlib.sha256(normalized.encode()).hexdigest()[:16]
        return f"rag:exact:{query_hash}"

    def _get_semantic_key(self, query: str) -> str:
        """Generate Redis key for semantic cache entry.

        Args:
            query: User query (will be normalized)

        Returns:
            Redis key string
        """
        normalized = self._normalize_query(query)
        query_hash = hashlib.sha256(normalized.encode()).hexdigest()[:16]
        return f"rag:semantic:{query_hash}"

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Compute cosine similarity between two vectors.

        Args:
            vec1: First vector
            vec2: Second vector

        Returns:
            Cosine similarity score (0.0-1.0)
        """
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return float(np.dot(vec1, vec2) / (norm1 * norm2))

    def get_exact(self, query: str) -> Optional[Dict[str, Any]]:
        """Try exact match cache lookup.

        This is the fastest path - O(1) hash lookup.

        Args:
            query: User query

        Returns:
            Cached response dict if found, None otherwise
        """
        if not self.enabled or not self.client:
            return None

        try:
            key = self._get_exact_key(query)
            cached = self.client.get(key)

            if cached:
                data = json.loads(cached.decode('utf-8'))
                logger.info(f"Cache HIT (exact): '{query[:50]}...'")
                # Update access time for LRU-like behavior
                self.client.expire(key, self.ttl_seconds)
                return data.get("response")

            return None

        except Exception as e:
            logger.warning(f"Cache exact lookup failed: {e}")
            return None

    def get_semantic(self, query: str, query_embedding: List[float]) -> Optional[Dict[str, Any]]:
        """Try semantic similarity cache lookup.

        Searches cached query embeddings for similar queries.
        This is slower than exact match but catches paraphrased questions.

        Args:
            query: User query (for logging)
            query_embedding: Query embedding vector

        Returns:
            Cached response dict if similar query found, None otherwise
        """
        if not self.enabled or not self.client:
            return None

        try:
            # Get all semantic cache keys
            keys = self.client.smembers("rag:semantic_keys")
            if not keys:
                return None

            query_vec = np.array(query_embedding, dtype=np.float32)
            best_match = None
            best_score = 0.0
            best_query = ""

            # Limit candidates to prevent slowdown with large cache
            candidates = list(keys)[:self.max_semantic_candidates]

            for key in candidates:
                try:
                    cached = self.client.get(key)
                    if not cached:
                        continue

                    data = json.loads(cached.decode('utf-8'))
                    cached_embedding = data.get("embedding")

                    if cached_embedding:
                        cached_vec = np.array(cached_embedding, dtype=np.float32)
                        score = self._cosine_similarity(query_vec, cached_vec)

                        if score >= self.similarity_threshold and score > best_score:
                            best_score = score
                            best_match = data.get("response")
                            best_query = data.get("query", "")

                except Exception as e:
                    logger.debug(f"Error checking cached entry {key}: {e}")
                    continue

            if best_match:
                logger.info(
                    f"Cache HIT (semantic, {best_score:.2%}): "
                    f"'{query[:30]}...' matched '{best_query[:30]}...'"
                )
                return best_match

            return None

        except Exception as e:
            logger.warning(f"Cache semantic lookup failed: {e}")
            return None

    def get(self, query: str, query_embedding: Optional[List[float]] = None) -> Optional[Dict[str, Any]]:
        """Try to get cached response (exact match first, then semantic).

        This is the main entry point for cache lookups.

        Args:
            query: User query
            query_embedding: Query embedding (required for semantic matching)

        Returns:
            Cached response dict if found, None otherwise
        """
        if not self.enabled:
            return None

        # Try exact match first (fastest)
        result = self.get_exact(query)
        if result:
            return result

        # Try semantic match if embedding provided
        if query_embedding:
            result = self.get_semantic(query, query_embedding)
            if result:
                return result

        logger.debug(f"Cache MISS: '{query[:50]}...'")
        return None

    def store(
        self,
        query: str,
        query_embedding: List[float],
        response: Dict[str, Any]
    ) -> bool:
        """Store query-response pair in cache.

        Stores both exact match key and semantic key for the query.

        Args:
            query: Original user query
            query_embedding: Query embedding vector
            response: RAG response dict (answer, sources, etc.)

        Returns:
            True if stored successfully, False otherwise
        """
        if not self.enabled or not self.client:
            return False

        try:
            # Prepare cache entry
            cache_data = {
                "query": query,
                "embedding": query_embedding,
                "response": response,
                "cached_at": time.time()
            }
            serialized = json.dumps(cache_data).encode('utf-8')

            # Store with exact match key
            exact_key = self._get_exact_key(query)
            self.client.setex(exact_key, self.ttl_seconds, serialized)

            # Store with semantic key and add to semantic keys set
            semantic_key = self._get_semantic_key(query)
            self.client.setex(semantic_key, self.ttl_seconds, serialized)
            self.client.sadd("rag:semantic_keys", semantic_key)

            # Set expiry on the semantic keys set entry
            # (cleaned up when individual keys expire via periodic cleanup)

            logger.debug(f"Cached response for: '{query[:50]}...'")
            return True

        except Exception as e:
            logger.warning(f"Failed to cache response: {e}")
            return False

    def invalidate(self, query: str) -> bool:
        """Remove a specific query from cache.

        Args:
            query: Query to invalidate

        Returns:
            True if removed, False otherwise
        """
        if not self.enabled or not self.client:
            return False

        try:
            exact_key = self._get_exact_key(query)
            semantic_key = self._get_semantic_key(query)

            self.client.delete(exact_key, semantic_key)
            self.client.srem("rag:semantic_keys", semantic_key)

            logger.info(f"Invalidated cache for: '{query[:50]}...'")
            return True

        except Exception as e:
            logger.warning(f"Failed to invalidate cache: {e}")
            return False

    def clear(self) -> bool:
        """Clear all cached queries.

        Returns:
            True if cleared successfully, False otherwise
        """
        if not self.enabled or not self.client:
            return False

        try:
            # Get all cache keys
            exact_keys = list(self.client.scan_iter(match="rag:exact:*"))
            semantic_keys = list(self.client.scan_iter(match="rag:semantic:*"))

            # Delete all keys
            if exact_keys:
                self.client.delete(*exact_keys)
            if semantic_keys:
                self.client.delete(*semantic_keys)

            # Clear semantic keys set
            self.client.delete("rag:semantic_keys")

            total_cleared = len(exact_keys) + len(semantic_keys)
            logger.info(f"Cleared {total_cleared} cache entries")
            return True

        except Exception as e:
            logger.warning(f"Failed to clear cache: {e}")
            return False

    def cleanup_expired(self) -> int:
        """Remove expired entries from semantic keys set.

        Redis TTL handles individual key expiration, but the semantic_keys set
        may contain references to expired keys. This cleans those up.

        Returns:
            Number of stale entries removed
        """
        if not self.enabled or not self.client:
            return 0

        try:
            keys = self.client.smembers("rag:semantic_keys")
            removed = 0

            for key in keys:
                if not self.client.exists(key):
                    self.client.srem("rag:semantic_keys", key)
                    removed += 1

            if removed > 0:
                logger.info(f"Cleaned up {removed} expired cache references")

            return removed

        except Exception as e:
            logger.warning(f"Failed to cleanup expired entries: {e}")
            return 0

    def stats(self) -> Dict[str, Any]:
        """Get cache statistics.

        Returns:
            Dict with cache stats (size, memory usage, etc.)
        """
        if not self.enabled or not self.client:
            return {"enabled": False, "status": "disabled"}

        try:
            exact_count = len(list(self.client.scan_iter(match="rag:exact:*", count=1000)))
            semantic_count = self.client.scard("rag:semantic_keys")

            # Get Redis memory info
            info = self.client.info("memory")

            return {
                "enabled": True,
                "status": "connected",
                "host": self.host,
                "port": self.port,
                "exact_entries": exact_count,
                "semantic_entries": semantic_count,
                "ttl_hours": self.ttl_seconds // 3600,
                "similarity_threshold": self.similarity_threshold,
                "redis_memory_used": info.get("used_memory_human", "unknown"),
                "redis_memory_peak": info.get("used_memory_peak_human", "unknown")
            }

        except Exception as e:
            return {
                "enabled": True,
                "status": f"error: {e}",
                "host": self.host,
                "port": self.port
            }


# Convenience function for creating cache from settings
def get_query_cache() -> QueryCache:
    """Create QueryCache instance from application settings.

    Returns:
        Configured QueryCache instance
    """
    from .config import settings

    return QueryCache(
        host=settings.REDIS_HOST,
        port=settings.REDIS_PORT,
        password=settings.REDIS_PASSWORD,
        ttl_hours=settings.REDIS_CACHE_TTL_HOURS,
        similarity_threshold=settings.CACHE_SIMILARITY_THRESHOLD,
        enabled=settings.CACHE_ENABLED
    )
