#!/usr/bin/env python3
"""
Count Chunks Per URL

This script shows how many chunks a given URL (or all URLs) are split into
in the Qdrant vector database.

Usage:
    # Count chunks for a specific URL
    python 3_chunks_per_url.py --url "https://wichita.edu/about/history.php"

    # Count chunks for all URLs (sorted by chunk count)
    python 3_chunks_per_url.py --all

    # Show top 20 URLs by chunk count
    python 3_chunks_per_url.py --all --top 20
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict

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


def count_chunks_per_url(client, collection_name: str, specific_url: str = None) -> Dict[str, int]:
    """
    Count chunks per source URL.

    Args:
        client: Qdrant client
        collection_name: Name of the collection
        specific_url: If provided, only count for this URL

    Returns:
        Dict mapping source_url -> chunk count
    """
    url_chunk_counts: Dict[str, int] = {}

    try:
        # Check if collection exists
        collections = client.get_collections().collections
        if not any(col.name == collection_name for col in collections):
            logger.warning(f"Collection '{collection_name}' doesn't exist")
            return url_chunk_counts

        collection_info = client.get_collection(collection_name)
        if collection_info.points_count == 0:
            logger.warning("Collection is empty")
            return url_chunk_counts

        logger.info(f"Total chunks in collection: {collection_info.points_count}")

        # If specific URL, use filter
        if specific_url:
            from qdrant_client.models import Filter, FieldCondition, MatchValue

            scroll_filter = Filter(
                must=[FieldCondition(key="source_url", match=MatchValue(value=specific_url))]
            )

            result, _ = client.scroll(
                collection_name=collection_name,
                scroll_filter=scroll_filter,
                limit=10000,
                with_payload=["source_url"],
                with_vectors=False
            )

            url_chunk_counts[specific_url] = len(result)
            return url_chunk_counts

        # Otherwise, count all URLs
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
                    url_chunk_counts[source_url] = url_chunk_counts.get(source_url, 0) + 1

            if total_processed % 10000 == 0:
                logger.info(f"Processed {total_processed} chunks...")

            if offset is None:
                break

        logger.info(f"Processed {total_processed} total chunks")
        return url_chunk_counts

    except Exception as e:
        logger.error(f"Error querying Qdrant: {e}")
        return {}


def main():
    parser = argparse.ArgumentParser(
        description="Count how many chunks each URL is split into"
    )
    parser.add_argument(
        "--url", "-u",
        type=str,
        help="Specific URL to count chunks for"
    )
    parser.add_argument(
        "--all", "-a",
        action="store_true",
        help="Count chunks for all URLs"
    )
    parser.add_argument(
        "--top", "-t",
        type=int,
        default=50,
        help="When using --all, show top N URLs by chunk count (default: 50)"
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if not args.url and not args.all:
        parser.error("Must specify either --url or --all")

    # Get configuration from environment
    qdrant_host = os.getenv("WUCHAT_QDRANT_HOST", "localhost")
    if qdrant_host == "qdrant":  # Docker hostname - use localhost for direct access
        qdrant_host = "localhost"
    qdrant_port = int(os.getenv("WUCHAT_QDRANT_PORT", "6333"))
    collection_name = os.getenv("WUCHAT_QDRANT_COLLECTION_NAME", "wuchat_docs")

    logger.info("=" * 70)
    logger.info("Chunk Count Per URL")
    logger.info("=" * 70)
    logger.info(f"Qdrant: {qdrant_host}:{qdrant_port}/{collection_name}")
    logger.info("=" * 70)

    # Connect to Qdrant
    from qdrant_client import QdrantClient
    client = QdrantClient(host=qdrant_host, port=qdrant_port, timeout=60)

    # Count chunks
    if args.url:
        logger.info(f"\nCounting chunks for: {args.url}")
        url_counts = count_chunks_per_url(client, collection_name, args.url)
    else:
        logger.info("\nCounting chunks for all URLs...")
        url_counts = count_chunks_per_url(client, collection_name)

    # Print results
    logger.info("")
    logger.info("=" * 70)
    logger.info("RESULTS")
    logger.info("=" * 70)

    if not url_counts:
        logger.info("No chunks found")
    elif args.url:
        # Single URL result
        count = url_counts.get(args.url, 0)
        logger.info(f"\nURL: {args.url}")
        logger.info(f"Chunks: {count}")
    else:
        # All URLs - sort by chunk count (descending)
        sorted_urls = sorted(
            url_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )

        logger.info(f"Total unique URLs: {len(sorted_urls)}")
        logger.info(f"Total chunks: {sum(url_counts.values())}")
        logger.info(f"\nTop {min(args.top, len(sorted_urls))} URLs by chunk count:")
        logger.info("")

        for url, count in sorted_urls[:args.top]:
            logger.info(f"  {count:>5} chunks  {url}")

        if len(sorted_urls) > args.top:
            logger.info(f"\n  ... and {len(sorted_urls) - args.top} more URLs")

        # Statistics
        if url_counts:
            avg_chunks = sum(url_counts.values()) / len(url_counts)
            max_chunks = max(url_counts.values())
            min_chunks = min(url_counts.values())
            logger.info("")
            logger.info(f"Statistics:")
            logger.info(f"  Average chunks per URL: {avg_chunks:.1f}")
            logger.info(f"  Max chunks: {max_chunks}")
            logger.info(f"  Min chunks: {min_chunks}")

    logger.info("=" * 70)


if __name__ == "__main__":
    main()
