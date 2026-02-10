#!/usr/bin/env python3
"""
Search Chunks by Metadata

This script allows searching for chunks using metadata filters.
Useful for finding chunks by source_file, source_url patterns, or other metadata.

Usage:
    # Find all chunks from a specific file
    python 6_search_by_metadata.py --source-file "about_history.md"

    # Find all chunks containing a URL pattern
    python 6_search_by_metadata.py --url-contains "admissions"

    # Find chunks with specific content hash
    python 6_search_by_metadata.py --hash "abc123..."

    # Combine with limit
    python 6_search_by_metadata.py --source-file "about_history.md" --limit 10
"""

import argparse
import logging
import os
import sys
from pathlib import Path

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


def search_by_metadata(
    client,
    collection_name: str,
    source_file: str = None,
    source_url: str = None,
    url_contains: str = None,
    content_hash: str = None,
    limit: int = 100
):
    """Search for chunks matching metadata criteria."""
    try:
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        # Check if collection exists
        collections = client.get_collections().collections
        if not any(col.name == collection_name for col in collections):
            logger.error(f"Collection '{collection_name}' doesn't exist")
            return

        # Build filter conditions
        must_conditions = []

        if source_file:
            must_conditions.append(
                FieldCondition(key="source_file", match=MatchValue(value=source_file))
            )

        if source_url:
            must_conditions.append(
                FieldCondition(key="source_url", match=MatchValue(value=source_url))
            )

        if content_hash:
            must_conditions.append(
                FieldCondition(key="content_hash", match=MatchValue(value=content_hash))
            )

        # For contains search, we'll need to scroll and filter client-side
        # since Qdrant doesn't support wildcard matching in filters
        if url_contains and not source_url:
            logger.info(f"Searching for URLs containing: '{url_contains}'")
            logger.info("(This requires scanning all chunks)")

            results = []
            offset = None
            batch_size = 1000
            scanned = 0

            while len(results) < limit:
                scroll_result, offset = client.scroll(
                    collection_name=collection_name,
                    limit=batch_size,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False
                )

                for point in scroll_result:
                    scanned += 1
                    source_url_val = point.payload.get("source_url", "")
                    if url_contains.lower() in source_url_val.lower():
                        results.append(point)
                        if len(results) >= limit:
                            break

                if offset is None:
                    break

            logger.info(f"Scanned {scanned} chunks, found {len(results)} matches")
            display_results(results, limit)
            return

        # For exact field matches, use filter
        if not must_conditions:
            logger.error("No search criteria provided")
            return

        scroll_filter = Filter(must=must_conditions)

        # Execute search
        result, _ = client.scroll(
            collection_name=collection_name,
            scroll_filter=scroll_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False
        )

        logger.info(f"Found {len(result)} matching chunks")
        display_results(result, limit)

    except Exception as e:
        logger.error(f"Error searching metadata: {e}")
        import traceback
        traceback.print_exc()


def display_results(results, limit):
    """Display search results."""
    logger.info("")
    logger.info("=" * 70)
    logger.info("RESULTS")
    logger.info("=" * 70)

    display_count = min(len(results), limit, 10)

    for i, point in enumerate(results[:display_count]):
        logger.info(f"\n[Chunk {i+1}]")
        logger.info(f"  Point ID: {point.id}")

        payload = point.payload
        if 'source_url' in payload:
            logger.info(f"  Source URL: {payload['source_url']}")
        if 'source_file' in payload:
            logger.info(f"  Source File: {payload['source_file']}")
        if 'chunk_index' in payload:
            logger.info(f"  Chunk Index: {payload['chunk_index']}")
        if 'content_hash' in payload:
            logger.info(f"  Content Hash: {payload['content_hash'][:16]}...")

        # Show preview of text
        if 'text' in payload:
            text_preview = payload['text'][:200].replace('\n', ' ')
            logger.info(f"  Text Preview: {text_preview}...")

    if len(results) > display_count:
        logger.info(f"\n... and {len(results) - display_count} more results")

    logger.info("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Search for chunks by metadata"
    )
    parser.add_argument(
        "--source-file",
        type=str,
        help="Exact source_file to match"
    )
    parser.add_argument(
        "--source-url",
        type=str,
        help="Exact source_url to match"
    )
    parser.add_argument(
        "--url-contains",
        type=str,
        help="Find URLs containing this substring (slower)"
    )
    parser.add_argument(
        "--hash",
        type=str,
        help="Exact content_hash to match"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Maximum number of results (default: 100)"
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
    logger.info("Search Chunks by Metadata")
    logger.info("=" * 70)
    logger.info(f"Qdrant: {qdrant_host}:{qdrant_port}/{collection_name}")
    logger.info("=" * 70)

    # Connect to Qdrant
    from qdrant_client import QdrantClient
    client = QdrantClient(host=qdrant_host, port=qdrant_port, timeout=60)

    # Perform search
    search_by_metadata(
        client=client,
        collection_name=collection_name,
        source_file=args.source_file,
        source_url=args.source_url,
        url_contains=args.url_contains,
        content_hash=args.hash,
        limit=args.limit
    )


if __name__ == "__main__":
    main()
