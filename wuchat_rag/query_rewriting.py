"""LLM-based query rewriting for improved retrieval.

Uses LLM to rewrite queries into better search queries before retrieval.
"""

import logging
from typing import Optional

from .llm_client import LLMClient, get_llm_client
from .config import settings
from .security import sanitize_for_logging

logger = logging.getLogger(__name__)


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
        
        rewrite_prompt = f"""Rewrite the following question into a search query optimized for finding information in academic documents about degree programs, courses, university administration, faculty, and general university information.

IMPORTANT: In this context, "WSU" refers to Wichita State University.

Original question: {query}

Instructions:
- Expand all abbreviations to their full academic degree names:
  * "MS" or "M.S." or "MSBA" or "M.S.B.A." -> "Master of Science" (add field name if present, e.g., "MS Business Analytics" -> "Master of Science in Business Analytics")
  * "MBA" or "M.B.A." -> "Master of Business Administration"
  * "PhD" or "Ph.D." -> "Doctor of Philosophy"
  * "BS" or "B.S." -> "Bachelor of Science"
  * "BA" or "B.A." -> "Bachelor of Arts"
  * "MA" or "M.A." -> "Master of Arts"
  * "Master's" or "Masters" -> "Master of Science" (or appropriate degree type)
- For list questions (e.g., "what are some programs", "what programs are offered"), keep the query general and focused on the subject area:
  * "what are some business programs" -> "business programs" or "business degree programs"
  * "what are the courses in MS Business Analytics" -> "Master of Science in Business Analytics courses" or "Business Analytics Master of Science courses"
- For questions about people, roles, or administration (e.g., "who is", "what is the name of"), simplify to focus on the key terms:
  * "who is the provost of WSU" -> "provost WSU" or "WSU provost" or "Wichita State University provost"
  * "who is the dean" -> "dean" (add field if specified, e.g., "business dean")
- Preserve important keywords: program names, degree types, subject areas, course names, roles, titles, names
- Add synonyms for academic terms: "offering" -> "offers", "has", "provides", "available"
- Keep the query concise and focused on the core information being sought
- Maintain the original intent while making it more searchable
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

