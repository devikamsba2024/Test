#!/usr/bin/env python3
"""
Sync Vector DB - Ingest All Documents with Optional Hash Metadata

This script ingests all documents from a folder into Qdrant vector database.
During ingestion, it checks if each document's URL exists in a hashes JSON file:
- If URL is found: adds the hash as metadata
- If URL is not found: leaves hash metadata empty and continues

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
            logger.warning(f"Hash file not found: {self.hash_file_path}")
            logger.warning("Proceeding without hash metadata")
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
            logger.warning("Proceeding without hash metadata")
            return False

    def _normalize_url(self, url: str) -> str:
        """Normalize URL for consistent comparison."""
        url = re.sub(r'^https?://', '', url)
        url = url.rstrip('/')
        url = url.lower()
        return url

    def get_hash(self, url: str) -> Optional[str]:
        """Get content hash for a URL. Returns None if URL not in registry."""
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


def get_all_markdown_files(docs_root: Path) -> List[Tuple[Path, Optional[str]]]:
    """
    Get all markdown files and their source URLs.
    Returns list of (file_path, source_url) tuples.
    """
    files_with_urls = []

    if not docs_root.exists():
        logger.error(f"Documents root does not exist: {docs_root}")
        return files_with_urls

    logger.info(f"Scanning {docs_root} for markdown files...")
    md_files = list(docs_root.rglob("*.md"))
    logger.info(f"Found {len(md_files)} markdown files")

    for md_file in md_files:
        source_url = extract_source_url_from_markdown(md_file)
        files_with_urls.append((md_file, source_url))

    return files_with_urls


def main():
    parser = argparse.ArgumentParser(description="Ingest all documents with optional hash metadata")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be done without making changes")
    parser.add_argument("--limit", type=int, help="Limit number of documents to process")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    parser.add_argument("--clear-collection", action="store_true", help="Clear collection before ingestion")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Get configuration from environment
    #docs_root = Path(os.getenv("DOCS_HOST_PATH", "/mnt/hdd1/wuchat_docs"))\
    docs_root = Path("/mnt/hdd1/scrapes/Scraper/v3_with_PDFs_Scraped data")
    hash_file = Path(os.getenv("WUCHAT_SCRAPER_HASH_FILE", "/mnt/hdd1/scrapes/url_hashes.json"))
    # For standalone scripts running outside Docker, default to localhost
    qdrant_host = os.getenv("WUCHAT_QDRANT_HOST", "localhost")
    if qdrant_host == "qdrant":  # Docker hostname - use localhost for direct access
        qdrant_host = "localhost"
    qdrant_port = int(os.getenv("WUCHAT_QDRANT_PORT", "6333"))
    collection_name = os.getenv("WUCHAT_QDRANT_COLLECTION_NAME", "wuchat_docs")

    logger.info("=" * 60)
    logger.info("Vector DB Ingestion Script - ALL DOCUMENTS")
    logger.info("=" * 60)
    logger.info(f"Documents root: {docs_root}")
    logger.info(f"Hash file: {hash_file}")
    logger.info(f"Qdrant: {qdrant_host}:{qdrant_port}/{collection_name}")
    if args.dry_run:
        logger.info("DRY RUN MODE - No changes will be made")
    if args.clear_collection:
        logger.info("CLEAR MODE - Collection will be cleared before ingestion")
    logger.info("=" * 60)

    # Load hash registry (optional - will continue without it)
    registry = HashRegistry(hash_file)
    hash_available = registry.load()

    if hash_available:
        logger.info(f"Hash metadata available for {len(registry)} URLs")
    else:
        logger.warning("Hash metadata not available - documents will be ingested without hash")

    # Get all markdown files
    logger.info("Discovering all markdown files...")
    all_files = get_all_markdown_files(docs_root)
    logger.info(f"Found {len(all_files)} total documents to process")

    # Apply limit if specified
    if args.limit:
        all_files = all_files[:args.limit]
        logger.info(f"Limited to {len(all_files)} documents")

    # Count how many will have hashes
    files_with_hash = 0
    files_without_hash = 0
    files_no_url = 0

    for file_path, source_url in all_files:
        if source_url is None:
            files_no_url += 1
        elif hash_available and registry.get_hash(source_url):
            files_with_hash += 1
        else:
            files_without_hash += 1

    # Print summary
    logger.info("")
    logger.info("=" * 60)
    logger.info("INGESTION SUMMARY")
    logger.info("=" * 60)
    logger.info(f"  Total documents to ingest: {len(all_files)}")
    logger.info(f"    With hash metadata:      {files_with_hash}")
    logger.info(f"    Without hash metadata:   {files_without_hash}")
    logger.info(f"    No source URL found:     {files_no_url}")
    logger.info("=" * 60)

    if args.dry_run:
        logger.info("")
        logger.info("DRY RUN - Would ingest:")
        for i, (file_path, source_url) in enumerate(all_files[:10]):
            rel_path = file_path.relative_to(docs_root)
            has_hash = hash_available and source_url and registry.get_hash(source_url)
            status = "✓ hash" if has_hash else "✗ no hash"
            logger.info(f"    {status} | {rel_path}")
        if len(all_files) > 10:
            logger.info(f"    ... and {len(all_files) - 10} more")
        logger.info("\nRun without --dry-run to apply changes.")
        return

    # Connect to Qdrant
    from qdrant_client import QdrantClient
    client = QdrantClient(host=qdrant_host, port=qdrant_port, timeout=60)

    # Clear collection if requested
    if args.clear_collection:
        logger.info("\nClearing collection...")
        try:
            collections = client.get_collections().collections
            if any(col.name == collection_name for col in collections):
                client.delete_collection(collection_name)
                logger.info(f"  Deleted collection: {collection_name}")
            else:
                logger.info(f"  Collection {collection_name} doesn't exist yet")
        except Exception as e:
            logger.error(f"Error clearing collection: {e}")

    # Process all documents
    logger.info(f"\nIngesting {len(all_files)} documents...")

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
    with_hash_count = 0
    without_hash_count = 0
    failed = []

    for file_path, source_url in all_files:
        try:
            rel_path = file_path.relative_to(docs_root)

            if not file_path.exists():
                logger.debug(f"File not found: {file_path}")
                continue

            # Load and chunk
            raw_text, extracted_source_url = load_markdown(file_path, return_raw=True)
            
            # Use extracted URL if source_url is None
            if source_url is None:
                source_url = extracted_source_url
            
            source_file = safe_filename(str(rel_path).replace("/", "_"))
            
            # Check if hash exists for this URL
            content_hash = None
            if hash_available and source_url:
                content_hash = registry.get_hash(source_url)

            chunks = chunk_text_markdown(
                text=raw_text,
                chunk_size=settings.CHUNK_SIZE,
                chunk_overlap=settings.CHUNK_OVERLAP,
                source_file=source_file,
                source_url=source_url if source_url else "",
                is_raw_text=True
            )

            # Add hash and file_path to chunks
            for chunk in chunks:
                chunk.content_hash = content_hash if content_hash else ""
                chunk.file_path = str(rel_path)

            if chunks:
                texts = [c.text for c in chunks]
                embeddings = emb.embed(texts, batch_size=32)
                vs.add_chunks(chunks, embeddings)
                total_chunks += len(chunks)
                processed += 1
                
                if content_hash:
                    with_hash_count += 1
                else:
                    without_hash_count += 1

            if processed % 100 == 0:
                logger.info(f"  Progress: {processed}/{len(all_files)} documents, {total_chunks} chunks")
                logger.info(f"    (with hash: {with_hash_count}, without hash: {without_hash_count})")

        except Exception as e:
            failed.append((str(rel_path), str(e)))
            logger.error(f"Failed to process {rel_path}: {e}")

    logger.info(f"\n  Ingested {total_chunks} chunks from {processed} documents")
    logger.info(f"    Documents with hash:    {with_hash_count}")
    logger.info(f"    Documents without hash: {without_hash_count}")
    if failed:
        logger.warning(f"  Failed: {len(failed)} documents")
        for file_path, error in failed[:5]:
            logger.warning(f"    {file_path}: {error}")
        if len(failed) > 5:
            logger.warning(f"    ... and {len(failed) - 5} more failures")

    # Final status
    logger.info("")
    logger.info("=" * 60)
    logger.info("INGESTION COMPLETE")
    try:
        final_count = client.get_collection(collection_name).points_count
        logger.info(f"Total chunks in Qdrant: {final_count}")
    except:
        pass
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
