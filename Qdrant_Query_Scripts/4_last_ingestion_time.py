#!/usr/bin/env python3
"""
Check Last Ingestion Time

This script checks when chunks were last ingested into Qdrant by examining
the point IDs (if they contain timestamps) or by checking for ingestion_time
metadata if available.

Note: Qdrant doesn't automatically track ingestion timestamps. This script
will show if there's a custom 'ingestion_time' field in metadata, or analyze
point creation patterns.

Usage:
    python 4_last_ingestion_time.py [--url "https://example.com"] [--verbose]
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Optional
from datetime import datetime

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


def analyze_ingestion_metadata(client, collection_name: str, specific_url: str = None):
    """
    Analyze ingestion timestamps if available in metadata.

    Args:
        client: Qdrant client
        collection_name: Name of the collection
        specific_url: If provided, only check for this URL
    """
    try:
        # Check if collection exists
        collections = client.get_collections().collections
        if not any(col.name == collection_name for col in collections):
            logger.warning(f"Collection '{collection_name}' doesn't exist")
            return

        collection_info = client.get_collection(collection_name)
        if collection_info.points_count == 0:
            logger.warning("Collection is empty")
            return

        logger.info(f"Total chunks in collection: {collection_info.points_count}")

        # Prepare filter if specific URL
        scroll_filter = None
        if specific_url:
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            scroll_filter = Filter(
                must=[FieldCondition(key="source_url", match=MatchValue(value=specific_url))]
            )

        # Sample some points to check metadata structure
        result, _ = client.scroll(
            collection_name=collection_name,
            scroll_filter=scroll_filter,
            limit=100,
            with_payload=True,
            with_vectors=False
        )

        # Check if ingestion_time or similar field exists
        has_ingestion_time = False
        has_timestamp = False
        ingestion_times = []

        for point in result:
            payload = point.payload

            # Check for common timestamp field names
            if 'ingestion_time' in payload:
                has_ingestion_time = True
                ingestion_times.append(payload['ingestion_time'])
            elif 'timestamp' in payload:
                has_timestamp = True
                ingestion_times.append(payload['timestamp'])
            elif 'created_at' in payload:
                has_timestamp = True
                ingestion_times.append(payload['created_at'])

        # Report findings
        logger.info("")
        logger.info("=" * 70)
        logger.info("INGESTION TIME ANALYSIS")
        logger.info("=" * 70)

        if specific_url:
            logger.info(f"URL: {specific_url}")
            logger.info(f"Chunks analyzed: {len(result)}")
        else:
            logger.info(f"Sample size: {len(result)} chunks")

        logger.info("")

        if has_ingestion_time or has_timestamp:
            logger.info("✓ Ingestion timestamps found in metadata!")
            logger.info("")

            if ingestion_times:
                # Try to parse and display times
                logger.info("Sample timestamps:")
                for ts in ingestion_times[:10]:
                    logger.info(f"  {ts}")
        else:
            logger.info("✗ No ingestion timestamp metadata found")
            logger.info("")
            logger.info("Note: Qdrant does not automatically track ingestion time.")
            logger.info("To track ingestion times, add 'ingestion_time' to metadata")
            logger.info("when calling add_chunks().")
            logger.info("")
            logger.info("Available metadata fields in sample:")
            if result:
                sample_keys = result[0].payload.keys()
                for key in sorted(sample_keys):
                    logger.info(f"  - {key}")

        # Show collection creation/modification info
        logger.info("")
        logger.info("Collection Info:")
        logger.info(f"  Total points: {collection_info.points_count}")
        logger.info(f"  Vector size: {collection_info.config.params.vectors.size if hasattr(collection_info.config.params.vectors, 'size') else 'N/A'}")

        logger.info("=" * 70)

    except Exception as e:
        logger.error(f"Error analyzing ingestion metadata: {e}")


def check_content_hashes_for_freshness(client, collection_name: str, specific_url: str = None):
    """
    Check content_hash field to identify which documents might be stale.
    Documents without hashes or with duplicate hashes might indicate issues.
    """
    try:
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        scroll_filter = None
        if specific_url:
            scroll_filter = Filter(
                must=[FieldCondition(key="source_url", match=MatchValue(value=specific_url))]
            )

        # Get chunks with metadata
        offset = None
        batch_size = 1000
        url_hashes: Dict[str, str] = {}
        chunks_without_hash = 0
        total_checked = 0

        logger.info("\nChecking content hashes...")

        while True:
            result, offset = client.scroll(
                collection_name=collection_name,
                scroll_filter=scroll_filter,
                limit=batch_size,
                offset=offset,
                with_payload=["source_url", "content_hash"],
                with_vectors=False
            )

            for point in result:
                total_checked += 1
                source_url = point.payload.get("source_url", "")
                content_hash = point.payload.get("content_hash", "")

                if not content_hash:
                    chunks_without_hash += 1
                elif source_url:
                    # Store the hash for each URL
                    if source_url not in url_hashes:
                        url_hashes[source_url] = content_hash

            if offset is None or (specific_url and total_checked > 0):
                break

        logger.info("")
        logger.info("=" * 70)
        logger.info("CONTENT HASH ANALYSIS")
        logger.info("=" * 70)
        logger.info(f"Chunks checked: {total_checked}")
        logger.info(f"Chunks without hash: {chunks_without_hash}")
        logger.info(f"Unique URLs with hash: {len(url_hashes)}")

        if specific_url and specific_url in url_hashes:
            logger.info("")
            logger.info(f"URL: {specific_url}")
            logger.info(f"Content Hash: {url_hashes[specific_url]}")
            logger.info("")
            logger.info("Note: If this hash differs from your scraper's hash file,")
            logger.info("the document may need to be re-ingested.")

        logger.info("=" * 70)

    except Exception as e:
        logger.error(f"Error checking content hashes: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Check last ingestion time for chunks"
    )
    parser.add_argument(
        "--url", "-u",
        type=str,
        help="Specific URL to check"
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
    logger.info("Last Ingestion Time Checker")
    logger.info("=" * 70)
    logger.info(f"Qdrant: {qdrant_host}:{qdrant_port}/{collection_name}")
    if args.url:
        logger.info(f"URL: {args.url}")
    logger.info("=" * 70)

    # Connect to Qdrant
    from qdrant_client import QdrantClient
    client = QdrantClient(host=qdrant_host, port=qdrant_port, timeout=60)

    # Analyze ingestion metadata
    analyze_ingestion_metadata(client, collection_name, args.url)

    # Check content hashes
    check_content_hashes_for_freshness(client, collection_name, args.url)


if __name__ == "__main__":
    main()
