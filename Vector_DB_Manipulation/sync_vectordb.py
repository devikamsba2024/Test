#!/usr/bin/env python3
"""
Sync Vector DB with Scraper Hash File

This script synchronizes the Qdrant vector database with documents from the scraper
pipeline using content hash-based change detection.

Operations performed:
- NEW documents: Ingest documents that exist in scraper but not in Qdrant
- UPDATED documents: Re-ingest documents where content hash has changed
- REMOVED documents: Delete chunks for documents no longer in scraper

Usage:
    python sync_vectordb.py [--dry-run] [--limit N]

Options:
    --dry-run       Show what would be done without making changes
    --limit N       Limit processing to N documents (for testing)
    --verbose       Enable verbose logging
"""

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

# Load environment variables
load_dotenv(Path(__file__).parent.parent / ".env")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class HashRegistry:
    """Registry for URL-to-hash mappings from scraper pipeline."""

    def __init__(self, hash_file_path: Path):
        self.hash_file_path = hash_file_path
        self._url_to_hash: Dict[str, str] = {}
        self._url_to_entry: Dict[str, dict] = {}

    def load(self) -> bool:
        """Load hash mappings from JSON file."""
        if not self.hash_file_path.exists():
            logger.error(f"Hash file not found: {self.hash_file_path}")
            return False

        try:
            with open(self.hash_file_path, 'r') as f:
                data = json.load(f)

            for key, entry in data.items():
                url = entry.get('url', '')
                content_hash = entry.get('hash', '')
                if url and content_hash:
                    normalized_url = self._normalize_url(url)
                    self._url_to_hash[normalized_url] = content_hash
                    self._url_to_entry[normalized_url] = entry

            logger.info(f"Loaded {len(self._url_to_hash)} URL hashes from {self.hash_file_path}")
            return True

        except Exception as e:
            logger.error(f"Failed to load hash file: {e}")
            return False

    def _normalize_url(self, url: str) -> str:
        """Normalize URL for consistent comparison."""
        url = re.sub(r'^https?://', '', url)
        url = url.rstrip('/')
        url = url.lower()
        return url

    def get_hash(self, url: str) -> Optional[str]:
        """Get content hash for a URL."""
        normalized = self._normalize_url(url)
        return self._url_to_hash.get(normalized)

    def get_all_urls(self) -> Set[str]:
        """Get all URLs in the registry."""
        return set(self._url_to_hash.keys())

    def __len__(self) -> int:
        return len(self._url_to_hash)


def extract_source_url_from_markdown(file_path: Path) -> Optional[str]:
    """Extract source URL from markdown file header."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i > 10:
                    break
                match = re.search(r'\*\*Source:\*\*\s*\[([^\]]+)\]\(([^)]+)\)', line)
                if match:
                    return match.group(2)
                match = re.search(r'Source:\s*(https?://[^\s\]]+)', line)
                if match:
                    return match.group(1)
    except Exception as e:
        logger.debug(f"Error reading source URL from {file_path}: {e}")
    return None


def build_url_to_filepath_mapping(docs_root: Path) -> Dict[str, str]:
    """Build mapping from source URLs to file paths by scanning markdown files."""
    url_to_filepath: Dict[str, str] = {}

    if not docs_root.exists():
        logger.warning(f"Documents root does not exist: {docs_root}")
        return url_to_filepath

    logger.info(f"Scanning {docs_root} for markdown files...")
    md_files = list(docs_root.rglob("*.md"))
    logger.info(f"Found {len(md_files)} markdown files")

    for md_file in md_files:
        source_url = extract_source_url_from_markdown(md_file)
        if source_url:
            normalized_url = re.sub(r'^https?://', '', source_url).rstrip('/').lower()
            rel_path = str(md_file.relative_to(docs_root))
            url_to_filepath[normalized_url] = rel_path

    logger.info(f"Built URL-to-filepath mapping with {len(url_to_filepath)} entries")
    return url_to_filepath


def get_qdrant_document_hashes(client, collection_name: str) -> Dict[str, str]:
    """Get all document hashes currently in Qdrant."""
    from qdrant_client.models import Filter

    url_to_hash: Dict[str, str] = {}

    try:
        # Check if collection exists
        collections = client.get_collections().collections
        if not any(col.name == collection_name for col in collections):
            logger.info(f"Collection '{collection_name}' doesn't exist yet")
            return url_to_hash

        collection_info = client.get_collection(collection_name)
        if collection_info.points_count == 0:
            logger.info("Collection is empty")
            return url_to_hash

        # Scroll through all points
        offset = None
        batch_size = 1000

        while True:
            result, offset = client.scroll(
                collection_name=collection_name,
                limit=batch_size,
                offset=offset,
                with_payload=["source_url", "content_hash"],
                with_vectors=False
            )

            for point in result:
                source_url = point.payload.get("source_url", "")
                content_hash = point.payload.get("content_hash", "")
                if source_url and content_hash:
                    normalized = re.sub(r'^https?://', '', source_url).rstrip('/').lower()
                    url_to_hash[normalized] = content_hash

            if offset is None:
                break

        logger.info(f"Found {len(url_to_hash)} unique documents in Qdrant")
        return url_to_hash

    except Exception as e:
        logger.error(f"Error getting Qdrant hashes: {e}")
        return {}


def compare_hashes(
    scraper_registry: HashRegistry,
    qdrant_hashes: Dict[str, str]
) -> Tuple[Set[str], Set[str], Set[str]]:
    """Compare scraper hashes with Qdrant hashes."""
    scraper_urls = scraper_registry.get_all_urls()
    qdrant_urls = set(qdrant_hashes.keys())

    new_urls = scraper_urls - qdrant_urls
    removed_urls = qdrant_urls - scraper_urls
    common_urls = scraper_urls & qdrant_urls

    updated_urls = set()
    for url in common_urls:
        scraper_hash = scraper_registry.get_hash(url)
        qdrant_hash = qdrant_hashes.get(url)
        if scraper_hash != qdrant_hash:
            updated_urls.add(url)

    return new_urls, updated_urls, removed_urls


def delete_chunks_by_url(client, collection_name: str, source_url: str) -> int:
    """Delete all chunks for a specific source URL."""
    from qdrant_client.models import Filter, FieldCondition, MatchValue

    try:
        # First count chunks
        scroll_result, _ = client.scroll(
            collection_name=collection_name,
            scroll_filter=Filter(
                must=[FieldCondition(key="source_url", match=MatchValue(value=source_url))]
            ),
            limit=10000,
            with_payload=False,
            with_vectors=False
        )

        count = len(scroll_result)
        if count == 0:
            return 0

        # Delete chunks
        client.delete(
            collection_name=collection_name,
            points_selector=Filter(
                must=[FieldCondition(key="source_url", match=MatchValue(value=source_url))]
            )
        )

        return count

    except Exception as e:
        logger.error(f"Error deleting chunks for {source_url}: {e}")
        return 0


def main():
    parser = argparse.ArgumentParser(description="Sync Vector DB with scraper hash file")
    parser.add_argument("--dry-run", action="store_true", help="Show changes without applying them")
    parser.add_argument("--limit", type=int, help="Limit number of documents to process")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Get configuration from environment
    #docs_root = Path(os.getenv("DOCS_HOST_PATH", "/mnt/hdd1/wuchat_docs"))
    docs_root = Path("/mnt/hdd1/scrapes/Scraper/v3_with_PDFs_Scraped data")
    hash_file = Path(os.getenv("WUCHAT_SCRAPER_HASH_FILE", "/mnt/hdd1/scrapes/url_hashes.json"))
    # For standalone scripts running outside Docker, default to localhost
    qdrant_host = os.getenv("WUCHAT_QDRANT_HOST", "localhost")
    if qdrant_host == "qdrant":  # Docker hostname - use localhost for direct access
        qdrant_host = "localhost"
    qdrant_port = int(os.getenv("WUCHAT_QDRANT_PORT", "6333"))
    collection_name = os.getenv("WUCHAT_QDRANT_COLLECTION_NAME", "wuchat_docs")

    logger.info("=" * 60)
    logger.info("Vector DB Sync Script")
    logger.info("=" * 60)
    logger.info(f"Documents root: {docs_root}")
    logger.info(f"Hash file: {hash_file}")
    logger.info(f"Qdrant: {qdrant_host}:{qdrant_port}/{collection_name}")
    if args.dry_run:
        logger.info("DRY RUN MODE - No changes will be made")
    logger.info("=" * 60)

    # Load hash registry
    registry = HashRegistry(hash_file)
    if not registry.load():
        logger.error("Failed to load hash registry")
        sys.exit(1)

    # Connect to Qdrant
    from qdrant_client import QdrantClient
    client = QdrantClient(host=qdrant_host, port=qdrant_port, timeout=60)

    # Get current Qdrant hashes
    logger.info("Getting current document hashes from Qdrant...")
    qdrant_hashes = get_qdrant_document_hashes(client, collection_name)

    # Compare hashes
    logger.info("Comparing hashes...")
    new_urls, updated_urls, removed_urls = compare_hashes(registry, qdrant_hashes)

    # Build URL to filepath mapping
    url_to_filepath = build_url_to_filepath_mapping(docs_root)

    # Apply limit if specified
    if args.limit:
        new_urls = set(list(new_urls)[:args.limit])
        updated_urls = set(list(updated_urls)[:max(0, args.limit - len(new_urls))])

    # Print summary
    logger.info("")
    logger.info("=" * 60)
    logger.info("SYNC SUMMARY")
    logger.info("=" * 60)
    logger.info(f"  Documents in scraper:  {len(registry)}")
    logger.info(f"  Documents in Qdrant:   {len(qdrant_hashes)}")
    logger.info("")
    logger.info(f"  NEW documents:         {len(new_urls)}")
    logger.info(f"  UPDATED documents:     {len(updated_urls)}")
    logger.info(f"  REMOVED documents:     {len(removed_urls)}")
    logger.info("=" * 60)

    if args.dry_run:
        logger.info("")
        logger.info("DRY RUN - Would process:")
        if new_urls:
            logger.info(f"\n  New documents (first 10):")
            for url in list(new_urls)[:10]:
                logger.info(f"    + {url}")
            if len(new_urls) > 10:
                logger.info(f"    ... and {len(new_urls) - 10} more")

        if updated_urls:
            logger.info(f"\n  Updated documents (first 10):")
            for url in list(updated_urls)[:10]:
                logger.info(f"    ~ {url}")
            if len(updated_urls) > 10:
                logger.info(f"    ... and {len(updated_urls) - 10} more")

        if removed_urls:
            logger.info(f"\n  Removed documents (first 10):")
            for url in list(removed_urls)[:10]:
                logger.info(f"    - {url}")
            if len(removed_urls) > 10:
                logger.info(f"    ... and {len(removed_urls) - 10} more")

        logger.info("\nRun without --dry-run to apply changes.")
        return

    # Process removals
    if removed_urls:
        logger.info(f"\nRemoving {len(removed_urls)} deleted documents...")
        removed_count = 0
        for url in removed_urls:
            full_url = f"https://{url}"
            chunks_deleted = delete_chunks_by_url(client, collection_name, full_url)
            if chunks_deleted > 0:
                removed_count += 1
                logger.debug(f"  Removed {chunks_deleted} chunks for {url}")
        logger.info(f"  Removed {removed_count} documents")

    # Process updates (delete old, will be re-ingested with new)
    if updated_urls:
        logger.info(f"\nRemoving old versions of {len(updated_urls)} updated documents...")
        for url in updated_urls:
            full_url = f"https://{url}"
            delete_chunks_by_url(client, collection_name, full_url)
        # Add to new_urls for ingestion
        new_urls.update(updated_urls)

    # Process new/updated documents
    if new_urls:
        logger.info(f"\nIngesting {len(new_urls)} new/updated documents...")

        # Import wuchat_rag modules
        from wuchat_rag.ingest import load_markdown, chunk_text_markdown
        from wuchat_rag.vectorstore import EmbeddingModel, QdrantVectorStore
        from wuchat_rag.security import safe_filename
        from wuchat_rag.config import settings

        # Initialize embedding model and vector store
        emb = EmbeddingModel(
            model_name=settings.EMBEDDING_MODEL_NAME,
            device=settings.EMBEDDING_DEVICE
        )
        vs = QdrantVectorStore(
            host=qdrant_host,
            port=qdrant_port,
            collection_name=collection_name
        )

        total_chunks = 0
        processed = 0
        failed = []

        for url in new_urls:
            try:
                file_path_rel = url_to_filepath.get(url)
                if not file_path_rel:
                    logger.debug(f"No file found for URL: {url}")
                    continue

                file_path = docs_root / file_path_rel
                if not file_path.exists():
                    logger.debug(f"File not found: {file_path}")
                    continue

                # Load and chunk
                raw_text, source_url = load_markdown(file_path, return_raw=True)
                source_file = safe_filename(file_path_rel.replace("/", "_"))
                content_hash = registry.get_hash(url)

                chunks = chunk_text_markdown(
                    text=raw_text,
                    chunk_size=settings.CHUNK_SIZE,
                    chunk_overlap=settings.CHUNK_OVERLAP,
                    source_file=source_file,
                    source_url=source_url,
                    is_raw_text=True
                )

                # Add hash and file_path to chunks
                for chunk in chunks:
                    chunk.content_hash = content_hash
                    chunk.file_path = file_path_rel

                if chunks:
                    texts = [c.text for c in chunks]
                    embeddings = emb.embed(texts, batch_size=32)
                    vs.add_chunks(chunks, embeddings)
                    total_chunks += len(chunks)
                    processed += 1

                if processed % 100 == 0:
                    logger.info(f"  Progress: {processed}/{len(new_urls)} documents, {total_chunks} chunks")

            except Exception as e:
                failed.append((url, str(e)))
                logger.error(f"Failed to process {url}: {e}")

        logger.info(f"\n  Ingested {total_chunks} chunks from {processed} documents")
        if failed:
            logger.warning(f"  Failed: {len(failed)} documents")

    # Final status
    logger.info("")
    logger.info("=" * 60)
    logger.info("SYNC COMPLETE")
    try:
        final_count = client.get_collection(collection_name).points_count
        logger.info(f"Total chunks in Qdrant: {final_count}")
    except:
        pass
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
