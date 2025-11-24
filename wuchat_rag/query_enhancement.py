"""Query enhancement for improved retrieval in RAG systems.

Implements query expansion, rephrasing, and normalization to improve
retrieval performance.
"""

import re
import logging
from typing import List, Set

logger = logging.getLogger(__name__)


def expand_query_with_synonyms(query: str) -> str:
    """Expand query with synonyms and related terms.
    
    Note: This is a lightweight expansion. For comprehensive expansion
    including abbreviation handling (MS -> Master of Science), use LLM query rewriting.
    
    Args:
        query: Original query string
        
    Returns:
        Expanded query string with synonyms added
    """
    # Lightweight synonym expansion only
    # Abbreviation expansion (MS, Master's -> Master of Science) is handled by LLM
    synonym_map = {
        'offering': ['offering', 'offers', 'has', 'provides', 'available'],
        'degree': ['degree', 'program', 'programs'],
    }
    
    # Extract key terms
    query_lower = query.lower()
    expanded_terms = []
    seen_terms = set()
    
    for key, synonyms in synonym_map.items():
        if key in query_lower:
            for syn in synonyms:
                if syn not in seen_terms:
                    expanded_terms.append(syn)
                    seen_terms.add(syn)
    
    # If we found expansions, add them
    if expanded_terms:
        expanded_query = f"{query} {' '.join(expanded_terms)}"
        logger.debug(f"Expanded query: {query} -> {expanded_query[:100]}")
        return expanded_query
    
    return query


def normalize_query(query: str) -> str:
    """Normalize query for better matching.
    
    Only performs basic normalization (whitespace, case).
    Abbreviation expansion is handled by LLM query rewriting.
    
    Args:
        query: Original query string
        
    Returns:
        Normalized query string
    """
    # Lowercase
    normalized = query.lower()
    
    # Remove extra whitespace
    normalized = re.sub(r'\s+', ' ', normalized).strip()
    
    # Basic normalization only - no abbreviation expansion
    # Abbreviations like "MS", "Master's" are expanded by LLM query rewriting
    return normalized


def create_query_variations(query: str) -> List[str]:
    """Create multiple query variations for better retrieval.
    
    Args:
        query: Original query string
        
    Returns:
        List of query variations
    """
    variations = [query]  # Always include original
    
    # Normalized version
    normalized = normalize_query(query)
    if normalized != query.lower():
        variations.append(normalized)
    
    # Expand with synonyms
    expanded = expand_query_with_synonyms(query)
    if expanded != query:
        variations.append(expanded)
    
    # Remove question words and rephrase
    question_words = ['is', 'are', 'does', 'do', 'can', 'could', 'will', 'would', 'what', 'which', 'where', 'when']
    words = query.lower().split()
    filtered = [w for w in words if w not in question_words]
    if len(filtered) != len(words):
        variations.append(' '.join(filtered))
    
    # Remove duplicates while preserving order
    seen = set()
    unique_variations = []
    for v in variations:
        v_lower = v.lower()
        if v_lower not in seen:
            seen.add(v_lower)
            unique_variations.append(v)
    
    return unique_variations


def enhance_query_for_retrieval(query: str, use_expansion: bool = True) -> str:
    """Main function to enhance query for better retrieval.
    
    Args:
        query: Original query string
        use_expansion: Whether to use synonym expansion
        
    Returns:
        Enhanced query string
    """
    enhanced = query
    
    if use_expansion:
        # Normalize first
        enhanced = normalize_query(enhanced)
        # Then expand with synonyms
        enhanced = expand_query_with_synonyms(enhanced)
    else:
        enhanced = normalize_query(enhanced)
    
    logger.debug(f"Query enhancement: {query[:50]}... -> {enhanced[:100]}...")
    return enhanced

