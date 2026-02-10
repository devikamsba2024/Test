#!/usr/bin/env python3
"""
Find Documents Without Content Hashes

This script identifies documents (unique source_file values) that have chunks
in Qdrant but are missing the 'content_hash' metadata field.

Usage:
    python 1_documents_without_hashes.py [--verbose]
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Set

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


def get_documents_without_hashes(client, collection_name: str) -> Dict[str, int]:
    """
    Get all documents (by source_file) that are missing content_hash.

    Returns:
        Dict mapping source_file -> count of chunks without hash
    """
    documents_without_hash: Dict[str, int] = {}

    try:
        # Check if collection exists
        collections = client.get_collections().collections
        if not any(col.name == collection_name for col in collections):
            logger.warning(f"Collection '{collection_name}' doesn't exist")
            return documents_without_hash

        collection_info = client.get_collection(collection_name)
        if collection_info.points_count == 0:
            logger.warning("Collection is empty")
            return documents_without_hash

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
                with_payload=["source_file", "source_url", "content_hash"],
                with_vectors=False
            )

            for point in result:
                total_processed += 1
                content_hash = point.payload.get("content_hash", "")
                source_file = point.payload.get("source_file", "unknown")

                # Check if content_hash is missing or empty
                if not content_hash:
                    documents_without_hash[source_file] = documents_without_hash.get(source_file, 0) + 1

            if total_processed % 10000 == 0:
                logger.info(f"Processed {total_processed} chunks...")

            if offset is None:
                break

        logger.info(f"Processed {total_processed} total chunks")
        return documents_without_hash

    except Exception as e:
        logger.error(f"Error querying Qdrant: {e}")
        return {}


def main():
    parser = argparse.ArgumentParser(
        description="Find documents without content_hash metadata"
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
    logger.info("Documents Without Content Hashes")
    logger.info("=" * 70)
    logger.info(f"Qdrant: {qdrant_host}:{qdrant_port}/{collection_name}")
    logger.info("=" * 70)

    # Connect to Qdrant
    from qdrant_client import QdrantClient
    client = QdrantClient(host=qdrant_host, port=qdrant_port, timeout=60)

    # Get documents without hashes
    logger.info("\nScanning for documents without content_hash...")
    docs_without_hash = get_documents_without_hashes(client, collection_name)

    # Print results
    logger.info("")
    logger.info("=" * 70)
    logger.info("RESULTS")
    logger.info("=" * 70)

    if not docs_without_hash:
        logger.info("✓ All documents have content_hash metadata!")
    else:
        logger.info(f"Found {len(docs_without_hash)} documents without content_hash:")
        logger.info("")

        # Sort by chunk count (descending)
        sorted_docs = sorted(
            docs_without_hash.items(),
            key=lambda x: x[1],
            reverse=True
        )

        total_chunks = sum(docs_without_hash.values())

        for source_file, chunk_count in sorted_docs:
            logger.info(f"  {source_file:60s}  {chunk_count:>5} chunks")

        logger.info("")
        logger.info(f"Total documents without hash: {len(docs_without_hash)}")
        logger.info(f"Total chunks without hash:    {total_chunks}")

    logger.info("=" * 70)


if __name__ == "__main__":
    main()
