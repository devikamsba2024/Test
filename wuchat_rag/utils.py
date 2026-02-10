"""Utility functions shared across the RAG pipeline.

Contains common helper functions for URL extraction, chunk parsing, and other utilities.
"""

import re
import logging
from typing import Optional, List

logger = logging.getLogger(__name__)


# Constants for query rewriting validation
MIN_QUERY_REWRITE_RATIO = 0.5  # Minimum length ratio for valid rewritten query (50% of original)
QUERY_REWRITE_MAX_TOKENS = 100  # Max tokens for LLM-based query rewriting


def extract_source_url(text: str) -> Optional[str]:
    """Extract source URL from chunk text.
    
    Searches for URLs in the format "Source: <URL>" in chunk text.
    Handles both full URLs (http:// or https://) and www. URLs.
    
    Args:
        text: Chunk text that may contain a Source URL
        
    Returns:
        Extracted URL string, or None if not found
        
    Example:
        Input: "Some text. Source: https://www.wichita.edu/academics/"
        Output: "https://www.wichita.edu/academics/"
    """
    if not text:
        return None
    
    # Pattern matches "Source:" followed by URL (http/https/www)
    source_pattern = r'Source:\s*(https?://[^\s\)]+|www\.[^\s\)]+)'
    source_match = re.search(source_pattern, text, re.IGNORECASE)
    
    if source_match:
        source_url = source_match.group(1)
        # Normalize www. URLs to https://
        if source_url.startswith('www.'):
            source_url = 'https://' + source_url
        return source_url
    
    return None


def extract_used_chunks_from_answer(answer: str) -> List[int]:
    """Extract chunk numbers that LLM identified as used in its response.
    
    Parses the CHUNKS_USED marker from LLM responses to identify which chunks
    were actually used to generate the answer. This allows filtering sources
    to only include relevant chunks.
    
    Args:
        answer: LLM response text that may contain "CHUNKS_USED: X,Y,Z"
        
    Returns:
        List of chunk indices (1-indexed) that LLM used, empty list if not found
        
    Example:
        Input: "Answer text. CHUNKS_USED: 3,1,5"
        Output: [3, 1, 5]
    """
    # Pattern matches "CHUNKS_USED:" followed by comma-separated numbers
    pattern = r'CHUNKS_USED:\s*(\d+(?:\s*,\s*\d+)*)'
    match = re.search(pattern, answer, re.IGNORECASE)
    
    if match:
        # Parse comma-separated numbers into list of integers
        chunk_numbers = [int(x.strip()) for x in match.group(1).split(',')]
        logger.debug(f"Extracted used chunks from LLM answer: {chunk_numbers}")
        return chunk_numbers
    
    return []


def remove_chunks_used_marker(answer: str) -> str:
    """Remove CHUNKS_USED marker from LLM response before returning to user.
    
    The CHUNKS_USED marker is used internally for source filtering but should
    not be shown to end users. This function cleans it from the response.
    
    Args:
        answer: LLM response text that may contain "CHUNKS_USED: X,Y,Z"
        
    Returns:
        Answer text with CHUNKS_USED marker removed
        
    Example:
        Input: "Answer text. CHUNKS_USED: 3,1,5"
        Output: "Answer text."
    """
    # Remove CHUNKS_USED line (case-insensitive) and strip whitespace
    cleaned = re.sub(r'CHUNKS_USED:.*', '', answer, flags=re.IGNORECASE).strip()
    return cleaned



