"""Hash-based sync utilities for incremental document updates.

Provides functions to load scraper hashes, compare with Qdrant metadata,
and sync only changed/new documents to avoid redundant re-ingestion.
"""

import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

from .config import settings

logger = logging.getLogger(__name__)


class HashRegistry:
    """Registry for URL-to-hash mappings from scraper pipeline."""

    def __init__(self, hash_file_path: Optional[Path] = None):
        """Initialize hash registry.

        Args:
            hash_file_path: Path to scraper hash JSON file.
                           Defaults to settings.SCRAPER_HASH_FILE
        """
        self.hash_file_path = hash_file_path or settings.SCRAPER_HASH_FILE
        self._url_to_hash: Dict[str, str] = {}
        self._url_to_entry: Dict[str, dict] = {}
        self._loaded = False

    def load(self) -> bool:
        """Load hash mappings from JSON file.

        Returns:
            True if loaded successfully, False otherwise
        """
        if self._loaded:
            return True

        if not self.hash_file_path:
            logger.warning("No scraper hash file configured (WUCHAT_SCRAPER_HASH_FILE)")
            return False

        if not self.hash_file_path.exists():
            logger.warning(f"Scraper hash file not found: {self.hash_file_path}")
            return False

        try:
            with open(self.hash_file_path, 'r') as f:
                data = json.load(f)

            # Build URL -> hash mapping
            # The JSON has keys like "wichita.edu/about/..." and values with "url" and "hash" fields
            for key, entry in data.items():
                url = entry.get('url', '')
                content_hash = entry.get('hash', '')
                if url and content_hash:
                    # Normalize URL for consistent lookup
                    normalized_url = self._normalize_url(url)
                    self._url_to_hash[normalized_url] = content_hash
                    self._url_to_entry[normalized_url] = entry

            self._loaded = True
            logger.info(f"Loaded {len(self._url_to_hash)} URL hashes from {self.hash_file_path}")
            return True

        except Exception as e:
            logger.error(f"Failed to load scraper hash file: {e}")
            return False

    def _normalize_url(self, url: str) -> str:
        """Normalize URL for consistent comparison.

        Removes protocol, trailing slashes, and converts to lowercase.

        Args:
            url: URL string to normalize

        Returns:
            Normalized URL string
        """
        # Remove protocol
        url = re.sub(r'^https?://', '', url)
        # Remove trailing slash
        url = url.rstrip('/')
        # Lowercase for case-insensitive comparison
        url = url.lower()
        return url

    def get_hash(self, url: str) -> Optional[str]:
        """Get content hash for a URL.

        Args:
            url: Source URL (can be with or without protocol)

        Returns:
            SHA256 hash string if found, None otherwise
        """
        if not self._loaded:
            self.load()

        normalized = self._normalize_url(url)
        return self._url_to_hash.get(normalized)

    def get_entry(self, url: str) -> Optional[dict]:
        """Get full entry for a URL (includes hash, timestamp, content_length).

        Args:
            url: Source URL

        Returns:
            Entry dict if found, None otherwise
        """
        if not self._loaded:
            self.load()

        normalized = self._normalize_url(url)
        return self._url_to_entry.get(normalized)

    def get_all_urls(self) -> Set[str]:
        """Get all URLs in the registry.

        Returns:
            Set of normalized URL strings
        """
        if not self._loaded:
            self.load()

        return set(self._url_to_hash.keys())

    def __len__(self) -> int:
        """Return number of entries in registry."""
        if not self._loaded:
            self.load()
        return len(self._url_to_hash)


def extract_source_url_from_markdown(file_path: Path) -> Optional[str]:
    """Extract source URL from markdown file header.

    Looks for pattern: > **Source:** [URL](URL)

    Args:
        file_path: Path to markdown file

    Returns:
        Source URL if found, None otherwise
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            # Read first few lines to find source header
            for i, line in enumerate(f):
                if i > 10:  # Only check first 10 lines
                    break

                # Match pattern: > **Source:** [URL](URL) or just URL
                match = re.search(r'\*\*Source:\*\*\s*\[([^\]]+)\]\(([^)]+)\)', line)
                if match:
                    return match.group(2)  # Return the URL in parentheses

                # Also match simpler format: Source: URL
                match = re.search(r'Source:\s*(https?://[^\s\]]+)', line)
                if match:
                    return match.group(1)

    except Exception as e:
        logger.debug(f"Error reading source URL from {file_path}: {e}")

    return None


def get_file_path_from_source_url(source_url: str, docs_root: Path) -> Optional[Path]:
    """Derive file path from source URL.

    Converts URL like https://wichita.edu/about/history.php
    to file path like about/history/history.md

    Args:
        source_url: Source URL from scraper
        docs_root: Root directory of documents

    Returns:
        Relative file path if derivable, None otherwise
    """
    try:
        # Parse URL path
        parsed = urlparse(source_url)
        path = parsed.path

        # Remove leading slash
        path = path.lstrip('/')

        # Handle .php extension - convert to .md
        if path.endswith('.php'):
            # Remove .php and add .md
            base_path = path[:-4]
            # Try common patterns
            possible_paths = [
                f"{base_path}.md",
                f"{base_path}/{base_path.split('/')[-1]}.md" if '/' in base_path else f"{base_path}/{base_path}.md",
            ]
        else:
            # For paths without .php, try adding index.md or using path as folder
            base_path = path.rstrip('/')
            possible_paths = [
                f"{base_path}.md",
                f"{base_path}/index.md",
            ]

        # Check which path exists
        for rel_path in possible_paths:
            full_path = docs_root / rel_path
            if full_path.exists():
                return Path(rel_path)

        # If none exist, return the first guess
        return Path(possible_paths[0]) if possible_paths else None

    except Exception as e:
        logger.debug(f"Error deriving file path from URL {source_url}: {e}")
        return None


def build_url_to_filepath_mapping(docs_root: Path) -> Dict[str, str]:
    """Build mapping from source URLs to file paths by scanning markdown files.

    Args:
        docs_root: Root directory containing markdown documents

    Returns:
        Dict mapping normalized URL -> relative file path
    """
    url_to_filepath: Dict[str, str] = {}

    if not docs_root.exists():
        logger.warning(f"Documents root does not exist: {docs_root}")
        return url_to_filepath

    # Scan all markdown files
    for md_file in docs_root.rglob("*.md"):
        source_url = extract_source_url_from_markdown(md_file)
        if source_url:
            # Normalize URL for consistent lookup
            normalized_url = re.sub(r'^https?://', '', source_url).rstrip('/').lower()
            rel_path = str(md_file.relative_to(docs_root))
            url_to_filepath[normalized_url] = rel_path

    logger.info(f"Built URL-to-filepath mapping with {len(url_to_filepath)} entries")
    return url_to_filepath


class DocumentSyncManager:
    """Manages sync operations between scraper hashes and Qdrant vector store."""

    def __init__(self, vector_store, hash_registry: Optional[HashRegistry] = None):
        """Initialize sync manager.

        Args:
            vector_store: QdrantVectorStore instance
            hash_registry: Optional HashRegistry instance (creates one if not provided)
        """
        self.vector_store = vector_store
        self.hash_registry = hash_registry or HashRegistry()

    def get_qdrant_document_hashes(self) -> Dict[str, str]:
        """Get all document hashes currently in Qdrant.

        Returns:
            Dict mapping source_url -> content_hash
        """
        url_to_hash: Dict[str, str] = {}

        try:
            # Scroll through all points to get unique URL/hash pairs
            # We need to get unique (source_url, content_hash) pairs
            offset = None
            batch_size = 1000

            while True:
                result, offset = self.vector_store.client.scroll(
                    collection_name=self.vector_store.collection_name,
                    limit=batch_size,
                    offset=offset,
                    with_payload=["source_url", "content_hash"],
                    with_vectors=False
                )

                for point in result:
                    source_url = point.payload.get("source_url", "")
                    content_hash = point.payload.get("content_hash", "")
                    if source_url and content_hash:
                        # Normalize URL
                        normalized = re.sub(r'^https?://', '', source_url).rstrip('/').lower()
                        url_to_hash[normalized] = content_hash

                if offset is None:
                    break

            logger.info(f"Found {len(url_to_hash)} unique documents in Qdrant with content hashes")
            return url_to_hash

        except Exception as e:
            logger.error(f"Error getting Qdrant document hashes: {e}")
            return {}

    def compare_hashes(self) -> Tuple[Set[str], Set[str], Set[str]]:
        """Compare scraper hashes with Qdrant hashes to find changes.

        Returns:
            Tuple of (new_urls, updated_urls, removed_urls)
            - new_urls: URLs in scraper but not in Qdrant (need ingestion)
            - updated_urls: URLs with different hashes (need re-ingestion)
            - removed_urls: URLs in Qdrant but not in scraper (need deletion)
        """
        # Load scraper hashes
        if not self.hash_registry.load():
            logger.warning("Could not load scraper hashes, cannot compare")
            return set(), set(), set()

        # Get Qdrant hashes
        qdrant_hashes = self.get_qdrant_document_hashes()
        scraper_urls = self.hash_registry.get_all_urls()
        qdrant_urls = set(qdrant_hashes.keys())

        # Find differences
        new_urls = scraper_urls - qdrant_urls
        removed_urls = qdrant_urls - scraper_urls
        common_urls = scraper_urls & qdrant_urls

        # Check for hash changes in common URLs
        updated_urls = set()
        for url in common_urls:
            scraper_hash = self.hash_registry.get_hash(url)
            qdrant_hash = qdrant_hashes.get(url)
            if scraper_hash != qdrant_hash:
                updated_urls.add(url)
                logger.debug(f"Hash changed for {url}: {qdrant_hash[:8]}... -> {scraper_hash[:8]}...")

        logger.info(
            f"Hash comparison: {len(new_urls)} new, {len(updated_urls)} updated, "
            f"{len(removed_urls)} removed, {len(common_urls) - len(updated_urls)} unchanged"
        )

        return new_urls, updated_urls, removed_urls

    def get_sync_stats(self) -> Dict:
        """Get statistics about sync status.

        Returns:
            Dict with sync statistics
        """
        new_urls, updated_urls, removed_urls = self.compare_hashes()

        scraper_count = len(self.hash_registry) if self.hash_registry._loaded else 0
        qdrant_count = len(self.get_qdrant_document_hashes())

        return {
            "scraper_documents": scraper_count,
            "qdrant_documents": qdrant_count,
            "new_documents": len(new_urls),
            "updated_documents": len(updated_urls),
            "removed_documents": len(removed_urls),
            "unchanged_documents": scraper_count - len(new_urls) - len(updated_urls),
            "needs_sync": len(new_urls) > 0 or len(updated_urls) > 0 or len(removed_urls) > 0
        }


# Global registry instance (lazy loaded)
_hash_registry: Optional[HashRegistry] = None


def get_hash_registry() -> HashRegistry:
    """Get or create global hash registry instance.

    Returns:
        HashRegistry instance
    """
    global _hash_registry
    if _hash_registry is None:
        _hash_registry = HashRegistry()
    return _hash_registry
