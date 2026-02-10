#!/usr/bin/env python3
"""
Qdrant Collection Statistics

This script provides comprehensive statistics about the Qdrant collection including:
- Total documents and chunks
- Vector dimensions and configuration
- Top sources by chunk count
- Metadata coverage analysis
- Storage size estimates

Usage:
    python 5_collection_stats.py [--verbose]
"""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Set
from collections import defaultdict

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


def get_collection_stats(client, collection_name: str):
    """Get comprehensive collection statistics."""
    try:
        # Check if collection exists
        collections = client.get_collections().collections
        if not any(col.name == collection_name for col in collections):
            logger.error(f"Collection '{collection_name}' doesn't exist")
            return

        collection_info = client.get_collection(collection_name)

        logger.info("")
        logger.info("=" * 70)
        logger.info("COLLECTION OVERVIEW")
        logger.info("=" * 70)
        logger.info(f"Collection name: {collection_name}")
        logger.info(f"Total chunks (points): {collection_info.points_count:,}")

        # Vector configuration
        vectors_config = collection_info.config.params.vectors
        if hasattr(vectors_config, 'size'):
            logger.info(f"Vector dimensions: {vectors_config.size}")
            logger.info(f"Distance metric: {vectors_config.distance}")

        # Check for sparse vectors (hybrid search)
        if hasattr(collection_info.config.params, 'sparse_vectors'):
            sparse_vectors = collection_info.config.params.sparse_vectors
            if sparse_vectors:
                logger.info("Sparse vectors: Enabled (hybrid search)")

        # Analyze metadata and documents
        logger.info("")
        logger.info("Analyzing metadata...")

        unique_urls: Set[str] = set()
        unique_files: Set[str] = set()
        chunk_counts: Dict[str, int] = defaultdict(int)
        metadata_fields: Dict[str, int] = defaultdict(int)
        has_hash_count = 0
        total_chunks = 0

        offset = None
        batch_size = 1000

        while True:
            result, offset = client.scroll(
                collection_name=collection_name,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )

            for point in result:
                total_chunks += 1
                payload = point.payload

                # Track unique URLs and files
                if 'source_url' in payload:
                    unique_urls.add(payload['source_url'])
                    chunk_counts[payload['source_url']] += 1

                if 'source_file' in payload:
                    unique_files.add(payload['source_file'])

                # Track metadata field coverage
                for field in payload.keys():
                    metadata_fields[field] += 1

                # Check for content hash
                if payload.get('content_hash'):
                    has_hash_count += 1

            if total_chunks % 10000 == 0:
                logger.info(f"  Processed {total_chunks} chunks...")

            if offset is None:
                break

        logger.info("")
        logger.info("=" * 70)
        logger.info("DOCUMENT STATISTICS")
        logger.info("=" * 70)
        logger.info(f"Total chunks: {total_chunks:,}")
        logger.info(f"Unique source URLs: {len(unique_urls):,}")
        logger.info(f"Unique source files: {len(unique_files):,}")

        if unique_urls:
            avg_chunks = total_chunks / len(unique_urls)
            logger.info(f"Average chunks per URL: {avg_chunks:.1f}")

        logger.info("")
        logger.info("=" * 70)
        logger.info("METADATA COVERAGE")
        logger.info("=" * 70)

        # Sort metadata fields by coverage
        sorted_fields = sorted(
            metadata_fields.items(),
            key=lambda x: x[1],
            reverse=True
        )

        for field, count in sorted_fields:
            coverage = (count / total_chunks * 100) if total_chunks > 0 else 0
            logger.info(f"  {field:30s}  {count:>10,} ({coverage:>5.1f}%)")

        # Content hash coverage
        logger.info("")
        hash_coverage = (has_hash_count / total_chunks * 100) if total_chunks > 0 else 0
        if hash_coverage == 100:
            logger.info(f"✓ All chunks have content_hash ({has_hash_count:,})")
        elif has_hash_count > 0:
            logger.info(f"⚠ Partial content_hash coverage: {has_hash_count:,}/{total_chunks:,} ({hash_coverage:.1f}%)")
        else:
            logger.info(f"✗ No content_hash metadata found")

        # Top URLs by chunk count
        logger.info("")
        logger.info("=" * 70)
        logger.info("TOP 20 URLS BY CHUNK COUNT")
        logger.info("=" * 70)

        sorted_urls = sorted(
            chunk_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )[:20]

        for url, count in sorted_urls:
            logger.info(f"  {count:>5} chunks  {url}")

        # Storage estimates
        logger.info("")
        logger.info("=" * 70)
        logger.info("STORAGE ESTIMATES")
        logger.info("=" * 70)

        if hasattr(vectors_config, 'size'):
            vector_dim = vectors_config.size
            # Each float32 = 4 bytes
            vector_size_mb = (total_chunks * vector_dim * 4) / (1024 * 1024)
            logger.info(f"Dense vectors: ~{vector_size_mb:.1f} MB")

        # Rough estimate for metadata (assume ~500 bytes per chunk)
        metadata_size_mb = (total_chunks * 500) / (1024 * 1024)
        logger.info(f"Metadata (estimated): ~{metadata_size_mb:.1f} MB")

        logger.info("=" * 70)

    except Exception as e:
        logger.error(f"Error getting collection stats: {e}")
        import traceback
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(
        description="Get comprehensive Qdrant collection statistics"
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
    logger.info("Qdrant Collection Statistics")
    logger.info("=" * 70)
    logger.info(f"Qdrant: {qdrant_host}:{qdrant_port}/{collection_name}")
    logger.info("=" * 70)

    # Connect to Qdrant
    from qdrant_client import QdrantClient
    client = QdrantClient(host=qdrant_host, port=qdrant_port, timeout=60)

    # Get statistics
    get_collection_stats(client, collection_name)


if __name__ == "__main__":
    main()
