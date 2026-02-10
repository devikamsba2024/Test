#!/usr/bin/env python3
"""
Compare Qdrant with Scraper Hash File

This script compares the URLs and content hashes in Qdrant with those in the
scraper's hash file to identify discrepancies:
- URLs in hash file but not in Qdrant (should be ingested)
- URLs in Qdrant but not in hash file (orphaned, should be deleted)
- URLs with mismatched hashes (should be re-ingested)

Usage:
    python 7_compare_with_hash_file.py
    python 7_compare_with_hash_file.py --hash-file /path/to/url_hashes.json
"""

import argparse
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Dict, Set, Tuple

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
    """Normalize URL for comparison."""
    url = re.sub(r'^https?://', '', url)
    url = url.rstrip('/')
    url = url.lower()
    return url


def load_scraper_hashes(hash_file: Path) -> Dict[str, str]:
    """Load URL to hash mapping from scraper hash file."""
    url_to_hash = {}

    if not hash_file.exists():
        logger.error(f"Hash file not found: {hash_file}")
        return url_to_hash

    try:
        with open(hash_file, 'r') as f:
            data = json.load(f)

        for key, entry in data.items():
            url = entry.get('url', '')
            content_hash = entry.get('hash', '')
            if url and content_hash:
                normalized_url = normalize_url(url)
                url_to_hash[normalized_url] = content_hash

        logger.info(f"Loaded {len(url_to_hash)} URL hashes from scraper file")
        return url_to_hash

    except Exception as e:
        logger.error(f"Failed to load hash file: {e}")
        return {}


def get_qdrant_hashes(client, collection_name: str) -> Dict[str, str]:
    """Get URL to hash mapping from Qdrant."""
    url_to_hash = {}

    try:
        # Check if collection exists
        collections = client.get_collections().collections
        if not any(col.name == collection_name for col in collections):
            logger.warning(f"Collection '{collection_name}' doesn't exist")
            return url_to_hash

        collection_info = client.get_collection(collection_name)
        if collection_info.points_count == 0:
            logger.warning("Collection is empty")
            return url_to_hash

        logger.info(f"Scanning {collection_info.points_count} chunks in Qdrant...")

        offset = None
        batch_size = 1000
        total_processed = 0

        while True:
            result, offset = client.scroll(
                collection_name=collection_name,
                limit=batch_size,
                offset=offset,
                with_payload=["source_url", "content_hash"],
                with_vectors=False
            )

            for point in result:
                total_processed += 1
                source_url = point.payload.get("source_url", "")
                content_hash = point.payload.get("content_hash", "")

                if source_url and content_hash:
                    normalized = normalize_url(source_url)
                    url_to_hash[normalized] = content_hash

            if total_processed % 10000 == 0:
                logger.info(f"  Processed {total_processed} chunks...")

            if offset is None:
                break

        logger.info(f"Found {len(url_to_hash)} unique URLs in Qdrant")
        return url_to_hash

    except Exception as e:
        logger.error(f"Error querying Qdrant: {e}")
        return {}


def compare_hashes(
    scraper_hashes: Dict[str, str],
    qdrant_hashes: Dict[str, str]
) -> Tuple[Set[str], Set[str], Set[str]]:
    """Compare scraper and Qdrant hashes."""
    scraper_urls = set(scraper_hashes.keys())
    qdrant_urls = set(qdrant_hashes.keys())

    # URLs only in scraper (need to ingest)
    missing_in_qdrant = scraper_urls - qdrant_urls

    # URLs only in Qdrant (orphaned)
    orphaned_in_qdrant = qdrant_urls - scraper_urls

    # URLs with mismatched hashes
    mismatched = set()
    common_urls = scraper_urls & qdrant_urls
    for url in common_urls:
        if scraper_hashes[url] != qdrant_hashes[url]:
            mismatched.add(url)

    return missing_in_qdrant, orphaned_in_qdrant, mismatched


def main():
    parser = argparse.ArgumentParser(
        description="Compare Qdrant with scraper hash file"
    )
    parser.add_argument(
        "--hash-file",
        type=str,
        help="Path to scraper hash file (default: from env WUCHAT_SCRAPER_HASH_FILE)"
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Get configuration
    qdrant_host = os.getenv("WUCHAT_QDRANT_HOST", "localhost")
    if qdrant_host == "qdrant":
        qdrant_host = "localhost"
    qdrant_port = int(os.getenv("WUCHAT_QDRANT_PORT", "6333"))
    collection_name = os.getenv("WUCHAT_QDRANT_COLLECTION_NAME", "wuchat_docs")

    hash_file_path = args.hash_file or os.getenv("WUCHAT_SCRAPER_HASH_FILE")
    if not hash_file_path:
        logger.error("No hash file specified. Use --hash-file or set WUCHAT_SCRAPER_HASH_FILE")
        sys.exit(1)

    hash_file = Path(hash_file_path)

    logger.info("=" * 70)
    logger.info("Compare Qdrant with Scraper Hash File")
    logger.info("=" * 70)
    logger.info(f"Qdrant: {qdrant_host}:{qdrant_port}/{collection_name}")
    logger.info(f"Hash file: {hash_file}")
    logger.info("=" * 70)

    # Load scraper hashes
    logger.info("\nLoading scraper hash file...")
    scraper_hashes = load_scraper_hashes(hash_file)

    if not scraper_hashes:
        logger.error("Failed to load scraper hashes")
        sys.exit(1)

    # Connect to Qdrant and get hashes
    from qdrant_client import QdrantClient
    client = QdrantClient(host=qdrant_host, port=qdrant_port, timeout=60)

    logger.info("\nLoading Qdrant hashes...")
    qdrant_hashes = get_qdrant_hashes(client, collection_name)

    # Compare
    logger.info("\nComparing hashes...")
    missing, orphaned, mismatched = compare_hashes(scraper_hashes, qdrant_hashes)

    # Report results
    logger.info("")
    logger.info("=" * 70)
    logger.info("COMPARISON RESULTS")
    logger.info("=" * 70)
    logger.info(f"URLs in scraper:  {len(scraper_hashes):>6,}")
    logger.info(f"URLs in Qdrant:   {len(qdrant_hashes):>6,}")
    logger.info("")
    logger.info(f"Missing in Qdrant (need to ingest):   {len(missing):>6,}")
    logger.info(f"Orphaned in Qdrant (need to delete):  {len(orphaned):>6,}")
    logger.info(f"Mismatched hashes (need to update):   {len(mismatched):>6,}")

    # Show samples
    if missing:
        logger.info("\nMissing in Qdrant (first 10):")
        for url in sorted(missing)[:10]:
            logger.info(f"  + {url}")
        if len(missing) > 10:
            logger.info(f"  ... and {len(missing) - 10} more")

    if orphaned:
        logger.info("\nOrphaned in Qdrant (first 10):")
        for url in sorted(orphaned)[:10]:
            logger.info(f"  - {url}")
        if len(orphaned) > 10:
            logger.info(f"  ... and {len(orphaned) - 10} more")

    if mismatched:
        logger.info("\nMismatched hashes (first 10):")
        for url in sorted(mismatched)[:10]:
            logger.info(f"  ~ {url}")
            logger.info(f"      Scraper: {scraper_hashes[url][:16]}...")
            logger.info(f"      Qdrant:  {qdrant_hashes[url][:16]}...")
        if len(mismatched) > 10:
            logger.info(f"  ... and {len(mismatched) - 10} more")

    # Recommendations
    logger.info("")
    logger.info("=" * 70)
    logger.info("RECOMMENDATIONS")
    logger.info("=" * 70)

    if missing or mismatched:
        logger.info("\nTo sync missing/updated documents:")
        logger.info("  cd ../Vector_DB_Manipulation")
        logger.info("  python sync_vectordb.py --dry-run  # Preview changes")
        logger.info("  python sync_vectordb.py            # Apply changes")

    if orphaned:
        logger.info("\nTo remove orphaned documents:")
        logger.info("  1. Save orphaned URLs to a file")
        logger.info("  2. Use delete_by_urls.py to remove them")

    if not (missing or orphaned or mismatched):
        logger.info("\n✓ Qdrant is in sync with scraper hash file!")

    logger.info("=" * 70)


if __name__ == "__main__":
    main()
