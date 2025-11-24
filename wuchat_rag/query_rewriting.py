"""LLM-based query rewriting for improved retrieval.

Uses LLM to rewrite queries into better search queries before retrieval.
"""

import logging
from typing import Optional

from .llm_client import OpenRouterClient, get_llm_client
from .config import settings
from .security import sanitize_for_logging

logger = logging.getLogger(__name__)


def rewrite_query_with_llm(
    query: str,
    llm_client: Optional[OpenRouterClient] = None,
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
        
        rewrite_prompt = f"""Rewrite the following question into a search query optimized for finding information in academic documents about degree programs, courses, and university information.

IMPORTANT: In this context, "WSU" ALWAYS refers to Wichita State University, NOT Washington State University.

Original question: {query}

Instructions:
- Keep all important keywords (degree names, program names, school names, subjects)
- If the query mentions "WSU", you can remove it or keep it, but DO NOT expand it to any university name
- NEVER change "WSU" to "Washington State University" - that is incorrect
- If you need to reference the university, use "Wichita State" or just remove the university reference entirely
- CRITICAL: Expand all abbreviations and variations to full forms:
  * "MS" or "M.S." or "ms" -> "Master of Science"
  * "Master's" or "Masters" or "master's" -> "Master of Science" (when asking about MS degrees)
  * "MBA" -> "Master of Business Administration"
  * "PhD" -> "Doctor of Philosophy"
  * "BS" -> "Bachelor of Science"
  * "BA" -> "Bachelor of Arts"
- Add synonyms for academic terms (e.g., "offering" -> "offers", "has", "provides")
- Remove unnecessary question words if they don't add meaning
- Keep the query concise but complete
- Preserve the original intent and key terms
- Focus on the core question: what program/degree is being asked about
- Output ONLY the rewritten query, nothing else

Rewritten search query:"""
        
        rewritten = llm.generate(
            prompt=rewrite_prompt,
            temperature=0.1,  # Low temperature for consistent rewriting
            max_tokens=100  # Short response
        )
        
        # Clean up the response
        rewritten = rewritten.strip()
        # Remove quotes if LLM added them
        rewritten = rewritten.strip('"').strip("'")
        
        logger.debug(f"Query rewriting: {query[:50]}... -> {rewritten[:100]}...")
        return rewritten
    
    except Exception as e:
        logger.warning(f"Query rewriting failed, using original query: {e}")
        return query  # Fallback to original query

