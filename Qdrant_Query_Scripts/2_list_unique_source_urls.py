#!/usr/bin/env python3
"""
List Unique Source URLs

This script extracts and lists all unique source URLs from the Qdrant vector database.
Optionally saves the list to a file.

Usage:
    python 2_list_unique_source_urls.py [--output urls.txt] [--verbose]
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Set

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


def get_unique_source_urls(client, collection_name: str) -> Set[str]:
    """
    Get all unique source URLs from Qdrant collection.

    Returns:
        Set of unique source URLs
    """
    unique_urls: Set[str] = set()

    try:
        # Check if collection exists
        collections = client.get_collections().collections
        if not any(col.name == collection_name for col in collections):
            logger.warning(f"Collection '{collection_name}' doesn't exist")
            return unique_urls

        collection_info = client.get_collection(collection_name)
        if collection_info.points_count == 0:
            logger.warning("Collection is empty")
            return unique_urls

        logger.info(f"Total chunks in collection: {collection_info.points_count}")

        # Scroll through all points
        offset = None
        batch_size = 1000
        total_processed = 0

        while True:
            result, offset = client.scroll(
                collection_name=collection_name,
                limit=batch_size,
                offset=offset,
                with_payload=["source_url"],
                with_vectors=False
            )

            for point in result:
                total_processed += 1
                source_url = point.payload.get("source_url", "")
                if source_url:
                    unique_urls.add(source_url)

            if total_processed % 10000 == 0:
                logger.info(f"Processed {total_processed} chunks, found {len(unique_urls)} unique URLs...")

            if offset is None:
                break

        logger.info(f"Processed {total_processed} total chunks")
        return unique_urls

    except Exception as e:
        logger.error(f"Error querying Qdrant: {e}")
        return set()


def main():
    parser = argparse.ArgumentParser(
        description="List all unique source URLs from Qdrant"
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output file to save URLs (one per line)"
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    # Get configuration from environment
    qdrant_host = os.getenv("WUCHAT_QDRANT_HOST", "localhost")
    if qdrant_host == "qdrant":  # Docker hostname - use localhost for direct access
        qdrant_host = "localhost"
    qdrant_port = int(os.getenv("WUCHAT_QDRANT_PORT", "6333"))
    collection_name = os.getenv("WUCHAT_QDRANT_COLLECTION_NAME", "wuchat_docs")

    logger.info("=" * 70)
    logger.info("List Unique Source URLs")
    logger.info("=" * 70)
    logger.info(f"Qdrant: {qdrant_host}:{qdrant_port}/{collection_name}")
    logger.info("=" * 70)

    # Connect to Qdrant
    from qdrant_client import QdrantClient
    client = QdrantClient(host=qdrant_host, port=qdrant_port, timeout=60)

    # Get unique URLs
    logger.info("\nExtracting unique source URLs...")
    unique_urls = get_unique_source_urls(client, collection_name)

    # Sort URLs alphabetically
    sorted_urls = sorted(unique_urls)

    # Print results
    logger.info("")
    logger.info("=" * 70)
    logger.info("RESULTS")
    logger.info("=" * 70)
    logger.info(f"Found {len(sorted_urls)} unique source URLs")
    logger.info("")

    # Print first 50 URLs
    display_count = min(50, len(sorted_urls))
    for url in sorted_urls[:display_count]:
        logger.info(f"  {url}")

    if len(sorted_urls) > display_count:
        logger.info(f"\n  ... and {len(sorted_urls) - display_count} more URLs")

    # Save to file if requested
    if args.output:
        output_path = Path(args.output)
        try:
            with open(output_path, 'w') as f:
                for url in sorted_urls:
                    f.write(f"{url}\n")
            logger.info(f"\n✓ Saved {len(sorted_urls)} URLs to {output_path}")
        except Exception as e:
            logger.error(f"Failed to write to {output_path}: {e}")

    logger.info("=" * 70)


if __name__ == "__main__":
    main()
