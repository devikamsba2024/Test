"""Query enhancement for improved retrieval in RAG systems.

Implements query expansion, rephrasing, and normalization to improve
retrieval performance.
"""

import re
import logging
from typing import List, Set

logger = logging.getLogger(__name__)


def expand_abbreviations(query: str) -> str:
    """Expand common academic abbreviations in the query.
    
    Handles abbreviations like MS, MSBA, MBA, etc. and expands them to full forms.
    For compound abbreviations like "MS Business Analytics" or "MSBA", expands appropriately.
    
    Args:
        query: Original query string
        
    Returns:
        Query with abbreviations expanded
    """
    expanded_query = query
    
    # Handle compound abbreviations first (e.g., MSBA, MS Business Analytics)
    # MSBA or M.S.B.A. -> Master of Science in Business Analytics
    expanded_query = re.sub(r'\bMSBA\b', 'Master of Science in Business Analytics', expanded_query, flags=re.IGNORECASE)
    expanded_query = re.sub(r'\bM\.S\.B\.A\.\b', 'Master of Science in Business Analytics', expanded_query, flags=re.IGNORECASE)
    
    # MS + field name pattern (e.g., "MS Business Analytics" -> "Master of Science in Business Analytics")
    # This handles cases like "MS Business Analytics", "MS Data Science", etc.
    def expand_ms_with_field(match):
        field = match.group(1).strip()  # Remove trailing whitespace
        return f'Master of Science in {field}'
    
    # Match MS or M.S. followed by capitalized field name (can have spaces)
    # Pattern: MS + space + (Capital letter followed by letters/spaces, ending at word boundary or punctuation)
    expanded_query = re.sub(r'\bMS\s+([A-Z][a-zA-Z\s]+?)(?=\s|$|,|\.|in|programs|courses)', expand_ms_with_field, expanded_query, flags=re.IGNORECASE)
    expanded_query = re.sub(r'\bM\.S\.\s+([A-Z][a-zA-Z\s]+?)(?=\s|$|,|\.|in|programs|courses)', expand_ms_with_field, expanded_query, flags=re.IGNORECASE)
    
    # Simple abbreviation expansion map
    # Use word boundaries to avoid partial matches
    abbreviation_map = {
        r'\bMS\b': 'Master of Science',
        r'\bM\.S\.\b': 'Master of Science',
        r'\bM\.S\b': 'Master of Science',
        r'\bMasters\b': 'Master of Science',
        r"\bMaster's\b": 'Master of Science',
        r"\bmaster's\b": 'Master of Science',
        r'\bMBA\b': 'Master of Business Administration',
        r'\bM\.B\.A\.\b': 'Master of Business Administration',
        r'\bPhD\b': 'Doctor of Philosophy',
        r'\bPh\.D\.\b': 'Doctor of Philosophy',
        r'\bPh\.D\b': 'Doctor of Philosophy',
        r'\bBS\b': 'Bachelor of Science',
        r'\bB\.S\.\b': 'Bachelor of Science',
        r'\bB\.S\b': 'Bachelor of Science',
        r'\bBA\b': 'Bachelor of Arts',
        r'\bB\.A\.\b': 'Bachelor of Arts',
        r'\bB\.A\b': 'Bachelor of Arts',
        r'\bMA\b': 'Master of Arts',
        r'\bM\.A\.\b': 'Master of Arts',
        r'\bM\.A\b': 'Master of Arts',
    }
    
    for abbrev, full_form in abbreviation_map.items():
        # Replace abbreviation with full form, case-insensitive
        expanded_query = re.sub(abbrev, full_form, expanded_query, flags=re.IGNORECASE)
    
    if expanded_query != query:
        logger.debug(f"Abbreviation expansion: {query} -> {expanded_query}")
    
    return expanded_query


def expand_query_with_synonyms(query: str) -> str:
    """Expand query with abbreviations for BM25 keyword search.
    
    Only expands abbreviations to help keyword matching:
    - "MS" -> "Master's" or "M.S" (in addition to "Master of Science")
    - "MBA" -> "M.B.A" (in addition to "Master of Business Administration")
    - "PhD" -> "Ph.D" (in addition to "Doctor of Philosophy")
    - etc.
    
    Does NOT add synonyms like "degree" to "program" queries, as programs
    can be certification programs, training programs, etc., not just degrees.
    
    This creates a semantically meaningful query for BM25 keyword search.
    For semantic search, the original query is used (embeddings understand synonyms).
    
    Args:
        query: Original query string
        
    Returns:
        Query with abbreviations expanded for keyword matching
    """
    # First expand abbreviations (MS -> Master of Science, etc.)
    expanded_query = expand_abbreviations(query)
    
    # Add common variations of abbreviations for better keyword matching
    # This helps when documents use "Master's" or "M.S" but query says "MS"
    # Only add variations, don't duplicate the full form
    abbreviation_variations = {
        r'\bMaster of Science\b': "Master's M.S",
        r'\bMaster of Business Administration\b': 'MBA M.B.A',
        r'\bMaster of Arts\b': 'M.A',
        r'\bBachelor of Science\b': 'B.S',
        r'\bBachelor of Arts\b': 'B.A',
        r'\bDoctor of Philosophy\b': 'Ph.D PhD',
    }
    
    for pattern, variations in abbreviation_variations.items():
        if re.search(pattern, expanded_query, flags=re.IGNORECASE):
            # Add variations after the full form (only if not already present)
            if not re.search(r'\b' + variations.split()[0] + r'\b', expanded_query, flags=re.IGNORECASE):
                expanded_query = re.sub(
                    pattern,
                    lambda m: f"{m.group(0)} {variations}",
                    expanded_query,
                    flags=re.IGNORECASE,
                    count=1
                )
            break  # Only expand first match to avoid duplication
    
    if expanded_query != query:
        logger.debug(f"Abbreviation expansion for BM25: {query} -> {expanded_query[:100]}")
    
    return expanded_query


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
        use_expansion: Whether to use synonym and abbreviation expansion
        
    Returns:
        Enhanced query string
    """
    enhanced = query
    
    if use_expansion:
        # First expand abbreviations (always do this if expansion is enabled)
        enhanced = expand_abbreviations(enhanced)
        # Normalize
        enhanced = normalize_query(enhanced)
        # Then expand with synonyms
        enhanced = expand_query_with_synonyms(enhanced)
    else:
        # Even without expansion, expand abbreviations (they're important)
        enhanced = expand_abbreviations(enhanced)
        enhanced = normalize_query(enhanced)
    
    logger.debug(f"Query enhancement: {query[:50]}... -> {enhanced[:100]}...")
    return enhanced

