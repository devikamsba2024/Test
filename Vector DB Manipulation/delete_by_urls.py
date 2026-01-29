#!/usr/bin/env python3
"""
Delete Chunks from Vector DB by URL List

This script deletes document chunks from the Qdrant vector database
for URLs listed in a text file.

Usage:
    python delete_by_urls.py urls_to_delete.txt [--dry-run]

Input file format (one URL per line):
    https://wichita.edu/about/history.php
    https://wichita.edu/admissions/apply.php
    wichita.edu/academics/programs.php

Options:
    --dry-run       Show what would be deleted without making changes
    --verbose       Enable verbose logging
"""

import argparse
import logging
import os
import re
import sys
from pathlib import Path
from typing import List, Tuple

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


def normalize_url(url: str) -> str:
    """Normalize URL by removing protocol and trailing slash."""
    url = url.strip()
    url = re.sub(r'^https?://', '', url)
    url = url.rstrip('/')
    return url


def load_urls_from_file(file_path: Path) -> List[str]:
    """Load URLs from a text file (one per line)."""
    if not file_path.exists():
        raise FileNotFoundError(f"URL file not found: {file_path}")

    urls = []
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            # Skip empty lines and comments
            if line and not line.startswith('#'):
                urls.append(normalize_url(line))

    return urls


def get_chunks_for_url(client, collection_name: str, source_url: str) -> List[dict]:
    """Get all chunk IDs and info for a specific source URL."""
    from qdrant_client.models import Filter, FieldCondition, MatchValue

    try:
        # Try multiple URL formats (with and without https://)
        url_variants = [
            source_url,
            f"https://{source_url}",
            f"http://{source_url}",
        ]

        all_results = []
        for url_variant in url_variants:
            result, _ = client.scroll(
                collection_name=collection_name,
                scroll_filter=Filter(
                    must=[FieldCondition(key="source_url", match=MatchValue(value=url_variant))]
                ),
                limit=10000,
                with_payload=["source_url", "source_file", "chunk_index"],
                with_vectors=False
            )
            if result:
                all_results.extend(result)
                break  # Found with this variant

        return [
            {
                "id": point.id,
                "source_url": point.payload.get("source_url", ""),
                "source_file": point.payload.get("source_file", ""),
                "chunk_index": point.payload.get("chunk_index", 0)
            }
            for point in all_results
        ]

    except Exception as e:
        logger.error(f"Error getting chunks for {source_url}: {e}")
        return []


def delete_chunks_by_url(client, collection_name: str, source_url: str) -> Tuple[int, bool]:
    """Delete all chunks for a specific source URL.

    Returns:
        Tuple of (chunks_deleted, success)
    """
    from qdrant_client.models import Filter, FieldCondition, MatchValue

    try:
        # Try multiple URL formats
        url_variants = [
            source_url,
            f"https://{source_url}",
            f"http://{source_url}",
        ]

        for url_variant in url_variants:
            # First count
            result, _ = client.scroll(
                collection_name=collection_name,
                scroll_filter=Filter(
                    must=[FieldCondition(key="source_url", match=MatchValue(value=url_variant))]
                ),
                limit=10000,
                with_payload=False,
                with_vectors=False
            )

            count = len(result)
            if count == 0:
                continue

            # Delete
            client.delete(
                collection_name=collection_name,
                points_selector=Filter(
                    must=[FieldCondition(key="source_url", match=MatchValue(value=url_variant))]
                )
            )

            return count, True

        return 0, True  # Not found is not an error

    except Exception as e:
        logger.error(f"Error deleting chunks for {source_url}: {e}")
        return 0, False


def main():
    parser = argparse.ArgumentParser(
        description="Delete chunks from Vector DB by URL list",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Example:
    python delete_by_urls.py urls_to_delete.txt --dry-run
    python delete_by_urls.py urls_to_delete.txt

Input file format (urls_to_delete.txt):
    # Comments start with #
    https://wichita.edu/about/history.php
    wichita.edu/admissions/apply.php
        """
    )
    parser.add_argument("url_file", type=Path, help="Text file containing URLs to delete (one per line)")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be deleted without making changes")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Get configuration from environment
    # For standalone scripts running outside Docker, default to localhost
    qdrant_host = os.getenv("WUCHAT_QDRANT_HOST", "localhost")
    if qdrant_host == "qdrant":  # Docker hostname - use localhost for direct access
        qdrant_host = "localhost"
    qdrant_port = int(os.getenv("WUCHAT_QDRANT_PORT", "6333"))
    collection_name = os.getenv("WUCHAT_QDRANT_COLLECTION_NAME", "wuchat_docs")

    logger.info("=" * 60)
    logger.info("Delete Chunks by URL List")
    logger.info("=" * 60)
    logger.info(f"URL file: {args.url_file}")
    logger.info(f"Qdrant: {qdrant_host}:{qdrant_port}/{collection_name}")
    if args.dry_run:
        logger.info("DRY RUN MODE - No changes will be made")
    logger.info("=" * 60)

    # Load URLs
    try:
        urls = load_urls_from_file(args.url_file)
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)

    logger.info(f"Loaded {len(urls)} URLs from file")

    if not urls:
        logger.warning("No URLs found in file")
        sys.exit(0)

    # Connect to Qdrant
    from qdrant_client import QdrantClient
    client = QdrantClient(host=qdrant_host, port=qdrant_port, timeout=60)

    # Check if collection exists
    try:
        collections = client.get_collections().collections
        if not any(col.name == collection_name for col in collections):
            logger.error(f"Collection '{collection_name}' does not exist")
            sys.exit(1)
        initial_count = client.get_collection(collection_name).points_count
        logger.info(f"Current chunks in collection: {initial_count}")
    except Exception as e:
        logger.error(f"Error connecting to Qdrant: {e}")
        sys.exit(1)

    # Process each URL
    logger.info("")
    total_deleted = 0
    successful = 0
    not_found = 0
    failed = 0

    for i, url in enumerate(urls, 1):
        if args.dry_run:
            chunks = get_chunks_for_url(client, collection_name, url)
            if chunks:
                logger.info(f"[{i}/{len(urls)}] Would delete {len(chunks)} chunks: {url}")
                total_deleted += len(chunks)
                successful += 1
            else:
                logger.info(f"[{i}/{len(urls)}] Not found: {url}")
                not_found += 1
        else:
            count, success = delete_chunks_by_url(client, collection_name, url)
            if success:
                if count > 0:
                    logger.info(f"[{i}/{len(urls)}] Deleted {count} chunks: {url}")
                    total_deleted += count
                    successful += 1
                else:
                    logger.debug(f"[{i}/{len(urls)}] Not found: {url}")
                    not_found += 1
            else:
                logger.error(f"[{i}/{len(urls)}] Failed: {url}")
                failed += 1

    # Summary
    logger.info("")
    logger.info("=" * 60)
    if args.dry_run:
        logger.info("DRY RUN SUMMARY (no changes made)")
    else:
        logger.info("DELETION COMPLETE")
    logger.info("=" * 60)
    logger.info(f"  URLs processed:    {len(urls)}")
    logger.info(f"  URLs with chunks:  {successful}")
    logger.info(f"  URLs not found:    {not_found}")
    if failed:
        logger.info(f"  URLs failed:       {failed}")
    logger.info(f"  Total chunks {'would be ' if args.dry_run else ''}deleted: {total_deleted}")

    if not args.dry_run:
        try:
            final_count = client.get_collection(collection_name).points_count
            logger.info(f"  Chunks remaining:  {final_count}")
        except:
            pass

    logger.info("=" * 60)


if __name__ == "__main__":
    main()
