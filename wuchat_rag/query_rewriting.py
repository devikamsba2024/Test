"""LLM-based query rewriting for improved retrieval.

Uses LLM to rewrite queries into better search queries before retrieval.
"""

import logging
import re
from typing import Optional, List

from .llm_client import LLMClient, get_llm_client
from .config import settings
from .security import sanitize_for_logging

logger = logging.getLogger(__name__)


def generate_smart_queries(
    query: str,
    llm_client: Optional[LLMClient] = None,
    num_queries: int = 2
) -> List[str]:
    """Generate smart query variations using strategic decomposition and expansion.
    
    Creates 2 strategic queries that:
    1. Decompose complex queries into focused sub-queries
    2. Expand with related terms and synonyms
    3. Target different aspects of the query
    
    This is more efficient and targeted than simple paraphrasing.
    
    Args:
        query: Original user query
        llm_client: Optional LLM client
        num_queries: Number of queries to generate (default: 2)
        
    Returns:
        List of strategic queries (includes original as first item)
    """
    try:
        llm = llm_client or get_llm_client()
        
        smart_prompt = f"""Generate {num_queries - 1} strategic query variations for semantic search. Use smart decomposition and expansion.

Original question: {query}

IMPORTANT: In this context, "WSU" refers to Wichita State University.

STRATEGY:

1. **Query Decomposition**  
   Break complex questions into focused, retrievable sub-queries.  
   Examples:  
   - "business programs" → ["business degree programs", "business majors"]  
   - "MS Business Analytics" → ["Master of Science Business Analytics", "MSBA program"]

2. **Term Expansion**  
   Add relevant related terms or synonyms to increase retrieval coverage.  
   Examples:  
   - "programs" → degrees, majors, courses  
   - "offered" → available, provided

3. **Aspect Variation**  
   Create queries emphasizing different angles of the same question.  
   Examples:  
   - If asking about programs → focus on program names, degree types, requirements  
   - If asking about a person → focus on role, name, title

4. **Abbreviation Expansion**  
   Always expand academic abbreviations.  
   - MS → Master of Science  
   - MSBA → Master of Science in Business Analytics  
   - MBA → Master of Business Administration

RULES:

- Each query must be optimized to retrieve **high-quality, distinct** semantic chunks.
- Queries must complement each other by targeting different aspects—not simple rephrasing.
- Preserve important keywords: program names, degree names, subjects, organizations.
- Keep queries concise and highly searchable.
- Do NOT generalize beyond the user's topic.
- Output ONLY the {num_queries - 1} strategic queries, one per line.  
- No explanations, no commentary, no numbering, no quotes.

Strategic queries:"""
        
        response = llm.generate(
            prompt=smart_prompt,
            temperature=0.2,  # Lower temperature for more focused, strategic queries
            max_tokens=150
        )
        
        # Parse the response - split by newlines
        queries = [query]  # Always include original
        for line in response.strip().split('\n'):
            line = line.strip()
            # Remove numbering if present (1., 2., etc.)
            line = re.sub(r'^\d+[\.\)]\s*', '', line)
            # Remove quotes
            line = line.strip('"').strip("'").strip()
            if line and line.lower() != query.lower() and len(line) > 5:
                queries.append(line)
        
        # Limit to num_queries
        queries = queries[:num_queries]
        
        logger.debug(f"Generated {len(queries)} smart query variations: {queries}")
        return queries
    
    except Exception as e:
        logger.warning(f"Smart query generation failed, using original query: {e}")
        return [query]


def generate_paraphrased_queries(
    query: str,
    llm_client: Optional[LLMClient] = None,
    num_variations: int = 3
) -> List[str]:
    """Generate multiple paraphrased versions of the query for better semantic retrieval.
    
    DEPRECATED: Use generate_smart_queries() instead for better efficiency.
    
    Creates 2-3 queries with similar meaning but different word usage and phrasing.
    This improves recall by catching chunks that use different terminology.
    
    Args:
        query: Original user query
        llm_client: Optional LLM client
        num_variations: Number of paraphrased queries to generate (default: 3)
        
    Returns:
        List of paraphrased queries (includes original as first item)
    """
    # Use smart query generation instead
    return generate_smart_queries(query, llm_client, num_variations=num_variations)


def rewrite_query_with_llm(
    query: str,
    llm_client: Optional[LLMClient] = None,
    use_rewriting: bool = True
) -> str:
    """Rewrite query using LLM for better retrieval.
    
    Converts natural language questions into optimized search queries
    that work better with semantic search.
    
    Args:
        query: Original user query
        llm_client: Optional LLM client
        use_rewriting: Whether to use LLM rewriting (can be disabled for speed)
        
    Returns:
        Rewritten query optimized for retrieval
    """
    if not use_rewriting:
        return query
    
    try:
        llm = llm_client or get_llm_client()
        
        rewrite_prompt = f"""You are an expert query generator for RAG (Retrieval-Augmented Generation) systems. Your task is to convert user questions into concise, searchable queries that preserve their meaning and key information.

Original question: {query}

CRITICAL:
- Stick strictly to the topic the user is asking about.
- Do NOT generalize, broaden, or change the subject.
- The rewritten query must remain focused on the exact entity, topic, or phrase the user asked about.

Your goal:
- Simplify the question into a short, focused search query (3–10 words).
- Preserve ALL important keywords: names, places, organizations, dates, topics, specific terms.
- Remove only filler/question words: what, who, where, when, how, is, are, the, a, an.
- Maintain the full intent and meaning of the user's question.

Guidelines:
- If the question is already concise, make minimal changes.
- If the question is long or unclear, extract the key concepts and simplify them.
- Always preserve named entities exactly as they appear.
- Expand abbreviations only for academic degrees, e.g.:
  - MS → Master of Science
  - MBA → Master of Business Administration

Output rules:
- Output only the rewritten query.
- No explanations, no commentary, no quotes.

Rewritten query:"""
        
        rewritten = llm.generate(
            prompt=rewrite_prompt,
            temperature=0.1,  # Low temperature for consistent rewriting
            max_tokens=100  # Short response
        )
        
        # Clean up the response
        rewritten = rewritten.strip()
        # Remove quotes if LLM added them
        rewritten = rewritten.strip('"').strip("'")

        # Fallback: if rewritten drops key terms, simplify original query
        import re
        stopwords = {"what","who","where","when","how","is","are","the","a","an","of","in","to","for","on","at","and","or","with","some"}
        orig_tokens = [w for w in re.findall(r"[A-Za-z0-9']+", query.lower()) if w not in stopwords and len(w) > 2]
        if orig_tokens:
            present = sum(1 for w in orig_tokens if w in rewritten.lower())
            # Require at least half of the key tokens to be present; otherwise fallback to simplified original
            threshold = max(1, len(orig_tokens) // 2) if len(orig_tokens) > 1 else 1
            if present < threshold:
                # Simplify original query by removing filler words
                simplified = re.sub(r'\b(what|who|where|when|how|is|are|the|a|an|of|in|to|for|on|at|and|or|with|some)\b', '', query.lower(), flags=re.IGNORECASE)
                simplified = ' '.join(simplified.split())  # Normalize whitespace
                logger.warning(f"Query rewriting lost key terms ({present}/{len(orig_tokens)} preserved). Using simplified original. Orig: '{query}' -> Rewritten: '{rewritten}' -> Fallback: '{simplified}'")
                return simplified if len(simplified) > 3 else query
        
        logger.debug(f"Query rewriting: {query[:50]}... -> {rewritten[:100]}...")
        return rewritten
    
    except Exception as e:
        logger.warning(f"Query rewriting failed, using original query: {e}")
        return query  # Fallback to original query

