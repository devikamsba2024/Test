"""End-to-end RAG pipeline: retrieve context and generate answer.

Implements the core RAG logic: query → retrieval → prompt construction → LLM generation.
"""

import logging
import re
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, asdict

from .config import settings
from .vectorstore import ChromaVectorStore, EmbeddingModel
from .llm_client import LLMClient, get_llm_client
from .security import (
    validate_query,
    sanitize_query,
    detect_prompt_injection,
    create_safe_system_prompt,
    sanitize_for_logging
)
from .reranking import (
    rerank_with_keyword_boost,
    rerank_with_best_method,
    extract_keywords_from_query
)

logger = logging.getLogger(__name__)


def is_chunk_relevant(text: str) -> bool:
    """Heuristic to decide if a chunk is relevant enough to show as a source.

    Currently returns True for all chunks so we don't accidentally hide anything.
    This hook exists so we can later plug in smarter filtering (e.g., keyword
    matching against the answer) without breaking the pipeline.
    """
    return True


@dataclass
class SourceMetadata:
    """Metadata for a source document chunk."""
    source_file: str
    chunk_index: int
    page_number: Optional[int] = None
    similarity_score: float = 0.0
    text_snippet: str = ""  # First 200 chars for preview
    source_url: Optional[str] = None  # Source URL extracted from chunk text


@dataclass
class RAGResponse:
    """Response from RAG pipeline."""
    answer: str
    sources: List[SourceMetadata]
    query: str
    num_chunks_retrieved: int = 0


class RAGPipeline:
    """End-to-end RAG pipeline for question answering."""
    
    def __init__(
        self,
        vector_store: ChromaVectorStore,
        embedding_model: EmbeddingModel,
        llm_client: Optional[LLMClient] = None
    ):
        """Initialize RAG pipeline.
        
        Args:
            vector_store: Initialized vector store instance
            embedding_model: Initialized embedding model instance
            llm_client: Optional LLM client (defaults to new instance from config)
        """
        self.vector_store = vector_store
        self.embedding_model = embedding_model
        self.llm_client = llm_client or get_llm_client()
        
        logger.info("RAG pipeline initialized")
    
    def answer_question(self, user_query: str) -> RAGResponse:
        """Answer a question using RAG pipeline.
        
        Args:
            user_query: User's question string
            
        Returns:
            RAGResponse with answer, sources, and metadata
            
        Raises:
            ValueError: If query is invalid or pipeline fails
            
        Security: Validates and sanitizes query, detects prompt injection,
        and uses hardened system prompt.
        """
        # Security: Validate query
        is_valid, error_msg = validate_query(user_query)
        if not is_valid:
            raise ValueError(error_msg or "Invalid query")
        
        # Security: Sanitize query
        sanitized_query = sanitize_query(user_query)
        
        # Security: Detect prompt injection (log but continue - let hardened prompt handle it)
        is_suspicious, pattern = detect_prompt_injection(sanitized_query)
        if is_suspicious:
            logger.warning(
                f"Potential prompt injection detected (pattern: {pattern}) "
                f"in query: {sanitize_for_logging(sanitized_query)}"
            )
            # Continue anyway - the hardened system prompt should protect against it
        
        # Check if vector store has documents
        if self.vector_store.count() == 0:
            logger.warning("Vector store is empty - cannot retrieve context")
            return RAGResponse(
                answer=(
                    "I don't have any documents indexed yet. "
                    "Please load documents first using the ingestion pipeline."
                ),
                sources=[],
                query=sanitized_query,
                num_chunks_retrieved=0
            )
        
        # Extract keywords for hybrid search (for reranking)
        keywords = extract_keywords_from_query(sanitized_query)
        logger.debug(f"Extracted keywords: {keywords}")
        
        # Use single query directly (no rewriting or expansion)
        query = sanitized_query
        
        logger.debug(f"Query: {sanitize_for_logging(query)}")
        
        # Set final retrieval count (same for all queries)
        # Retrieve 2x MAX_RETRIEVED_CHUNKS to have enough candidates for reranking
        final_retrieval_k = settings.MAX_RETRIEVED_CHUNKS * 2
        retrieval_k = final_retrieval_k
        
        # Strategy: Single semantic query + BM25 (hybrid search)
        # Run BM25 search first (pre-compute for reuse)
        bm25_results = None
        if settings.USE_HYBRID_SEARCH:
            try:
                from wuchat_rag.vectorstore import BM25_AVAILABLE
                if BM25_AVAILABLE:
                    bm25_results = self.vector_store._bm25_search(query, k=retrieval_k)
                    logger.debug(f"BM25 search: {len(bm25_results) if bm25_results else 0} results")
            except Exception as e:
                logger.warning(f"BM25 search failed: {e}")
                bm25_results = None
        
        # Single semantic search with hybrid BM25
        # Use is_query=True to apply query prefix for BGE models
        query_embedding = self.embedding_model.embed([query], is_query=True)[0]
        retrieved = self.vector_store.retrieve(
            query_embedding=query_embedding,
            k=retrieval_k,
            score_threshold=settings.RETRIEVAL_SCORE_THRESHOLD,
            query_text=query,  # Same query for BM25
            use_bm25=settings.USE_HYBRID_SEARCH,
            precomputed_bm25_results=bm25_results
        )
        
        logger.debug(f"Retrieved {len(retrieved)} chunks with single query hybrid search")
        
        # Limit to final retrieval count
        if retrieved:
            logger.debug(f"Before limiting: {len(retrieved)} chunks retrieved")
            retrieved = retrieved[:final_retrieval_k]
            logger.debug(f"After limiting to {final_retrieval_k}: {len(retrieved)} chunks")
            
            # Debug: Show which documents chunks came from
            doc_counts = {}
            for chunk, score in retrieved:
                doc_counts[chunk.source_file] = doc_counts.get(chunk.source_file, 0) + 1
            logger.debug(f"Retrieved chunks from {len(doc_counts)} documents: {dict(sorted(doc_counts.items(), key=lambda x: x[1], reverse=True))}")
        
        # Semantic reranking with model (or keyword boost fallback)
        if settings.USE_RERANKING and retrieved:
            # Use reranker model if available, otherwise keyword boost
            # Dynamically set reranker top K based on available chunks
            # This ensures we rerank all chunks, not just a fixed number
            reranker_top_k = min(settings.RERANKER_TOP_K, len(retrieved))
            logger.debug(f"Before reranking: {len(retrieved)} chunks")
            retrieved_before_rerank = [(chunk.source_file, chunk.chunk_index, score) for chunk, score in retrieved[:reranker_top_k]]
            retrieved = rerank_with_best_method(
                query=sanitized_query,
                chunks=retrieved,
                query_keywords=keywords,
                top_k=reranker_top_k
            )
            logger.debug(f"Semantic reranking applied (model or keyword boost) - reranked {reranker_top_k} chunks")
            
            # Debug: Show reranking results
            if retrieved:
                logger.debug(f"After reranking: {len(retrieved)} chunks")
                doc_counts_after = {}
                for chunk, score in retrieved[:10]:  # Top 10 after reranking
                    doc_counts_after[chunk.source_file] = doc_counts_after.get(chunk.source_file, 0) + 1
                    logger.debug(f"  [{score:.4f}] {chunk.source_file} (chunk {chunk.chunk_index})")
                logger.debug(f"Top chunks after reranking from {len(doc_counts_after)} documents: {dict(sorted(doc_counts_after.items(), key=lambda x: x[1], reverse=True))}")
        
        # Limit to top k results after reranking
        logger.debug(f"Before final limit ({settings.MAX_RETRIEVED_CHUNKS}): {len(retrieved)} chunks available")
        retrieved = retrieved[:settings.MAX_RETRIEVED_CHUNKS]
        
        logger.info(f"Retrieved {len(retrieved)} chunks after single query hybrid search and reranking")
        
        # Debug: Show final chunks being sent to LLM with document breakdown
        if retrieved:
            final_doc_counts = {}
            logger.debug("=== FINAL CHUNKS SENT TO LLM ===")
            for idx, (chunk, score) in enumerate(retrieved, 1):
                final_doc_counts[chunk.source_file] = final_doc_counts.get(chunk.source_file, 0) + 1
                chunk_preview = chunk.text[:100].replace('\n', ' ') if chunk.text else ""
                logger.debug(f"  {idx}. [{score:.4f}] {chunk.source_file} (chunk {chunk.chunk_index}): {chunk_preview}...")
            logger.debug(f"=== Chunks by document: {dict(sorted(final_doc_counts.items(), key=lambda x: x[1], reverse=True))} ===")
        
        if not retrieved:
            logger.info("No relevant chunks found for query")
            return RAGResponse(
                answer=(
                    "I couldn't find any relevant information in the documents "
                    "to answer your question. Please try rephrasing or ask about "
                    "a different topic."
                ),
                sources=[],
                query=sanitized_query,
                num_chunks_retrieved=0
            )
        
        # Build context from retrieved chunks
        context_parts = []
        sources = []
        top_chunk_source_url = None
        
        # Extract query keywords for filtering relevant sources
        query_keywords_lower = [kw.lower() for kw in keywords]
        
        def extract_source_url(text: str) -> Optional[str]:
            """Extract source URL from chunk text."""
            import re as re_module
            if not text:
                return None
            source_pattern = r'Source:\s*(https?://[^\s\)]+|www\.[^\s\)]+)'
            source_match = re_module.search(source_pattern, text, re_module.IGNORECASE)
            if source_match:
                source_url = source_match.group(1)
                if source_url.startswith('www.'):
                    source_url = 'https://' + source_url
                return source_url
            return None
        
        def extract_used_chunks_from_answer(answer: str) -> List[int]:
            """Extract chunk numbers that LLM identified as used.
            
            Looks for pattern: CHUNKS_USED: X,Y,Z
            Returns list of chunk indices (1-indexed).
            """
            import re as re_module
            pattern = r'CHUNKS_USED:\s*(\d+(?:\s*,\s*\d+)*)'
            match = re_module.search(pattern, answer, re_module.IGNORECASE)
            if match:
                chunk_numbers = [int(x.strip()) for x in match.group(1).split(',')]
                logger.debug(f"Extracted used chunks from LLM answer: {chunk_numbers}")
                return chunk_numbers
            return []
        
        def find_source_file_for_url(source_url: str) -> Optional[str]:
            """Find the correct source_file (filename) for a given source_url by querying the vector store.
            
            Uses a sample-based approach for efficiency - queries a limited number of chunks
            that likely contain the URL.
            
            Args:
                source_url: The source URL to look up
                
            Returns:
                The source_file (filename) that corresponds to this URL, or None if not found
            """
            if not source_url:
                return None
            
            try:
                # Use a more efficient approach: query chunks that contain the URL
                # Search for chunks with the URL in their text (sample-based for performance)
                logger.debug(f"Looking up source_file for URL: {source_url}")
                
                # Try to find chunks containing this URL by searching document text
                # Use a reasonable limit to avoid performance issues
                search_limit = 1000  # Sample up to 1000 chunks for URL matching
                all_results = self.vector_store.collection.get(limit=search_limit)
                
                if all_results and all_results.get("documents") and all_results.get("metadatas"):
                    from collections import Counter
                    source_file_counts = Counter()
                    
                    # Check each chunk's text for the source URL
                    source_pattern = f"Source: {source_url}"
                    for i, doc_text in enumerate(all_results["documents"]):
                        # Check if this chunk contains the source URL
                        if source_pattern in doc_text or source_url in doc_text:
                            metadata = all_results["metadatas"][i] if i < len(all_results["metadatas"]) else {}
                            source_file = metadata.get("source_file")
                            if source_file:
                                source_file_counts[source_file] += 1
                    
                    # Return the most common source_file for this URL
                    if source_file_counts:
                        most_common = source_file_counts.most_common(1)[0]
                        logger.info(f"Found source_file '{most_common[0]}' for URL '{source_url}' ({most_common[1]} occurrences)")
                        return most_common[0]
                    else:
                        logger.debug(f"No chunks found with URL '{source_url}' in sampled chunks")
            except Exception as e:
                logger.warning(f"Error finding source_file for URL '{source_url}': {e}")
            
            return None
        
        # Since chunks are sorted by score (highest first), first chunk has highest score
        # Extract source URL from first chunk (most relevant)
        if retrieved:
            first_chunk, _ = retrieved[0]
            top_chunk_source_url = extract_source_url(first_chunk.text)
        
        # Build a cache of URL -> source_file mappings to avoid repeated queries
        url_to_source_file_cache = {}
        
        for chunk, similarity_score in retrieved:
            context_parts.append(chunk.text)
            
            # Extract source URL from chunk text
            chunk_source_url = extract_source_url(chunk.text)
            
            # Find the correct source_file that matches this source_url
            # Use cache to avoid repeated queries for the same URL
            correct_source_file = chunk.source_file  # Default to chunk's source_file
            if chunk_source_url:
                if chunk_source_url not in url_to_source_file_cache:
                    # Query vector store to find correct source_file for this URL
                    found_source_file = find_source_file_for_url(chunk_source_url)
                    url_to_source_file_cache[chunk_source_url] = found_source_file or chunk.source_file
                
                correct_source_file = url_to_source_file_cache[chunk_source_url]
                
                # Log if there's a mismatch
                if correct_source_file != chunk.source_file:
                    logger.info(
                        f"Corrected source_file: '{chunk.source_file}' -> '{correct_source_file}' "
                        f"for URL '{chunk_source_url}'"
                    )
            
            # Only add to sources if chunk is relevant to the query
            if is_chunk_relevant(chunk.text):
                sources.append(SourceMetadata(
                    source_file=correct_source_file,
                    chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number,
                    similarity_score=round(similarity_score, 3),
                    text_snippet="",  # Not needed - frontend only shows filename
                    source_url=chunk_source_url
                ))
        
        context = settings.CONTEXT_SEPARATOR.join(context_parts)
        
        logger.info(f"Retrieved {len(retrieved)} chunks for query")
        
        # Debug: Show context summary
        logger.debug(f"Context built from {len(context_parts)} chunks, total length: {len(context)} characters")
        context_doc_counts = {}
        for chunk, _ in retrieved:
            context_doc_counts[chunk.source_file] = context_doc_counts.get(chunk.source_file, 0) + 1
        logger.debug(f"Context contains chunks from {len(context_doc_counts)} documents: {dict(sorted(context_doc_counts.items(), key=lambda x: x[1], reverse=True))}")
        
        # Security: Create hardened system prompt
        safe_prompt = create_safe_system_prompt(
            context=context,
            user_query=sanitized_query,
            top_chunk_source_url=top_chunk_source_url
        )
        
        # Debug: Show prompt summary (first 500 chars to avoid logging huge prompts)
        logger.debug(f"LLM prompt length: {len(safe_prompt)} characters")
        logger.debug(f"LLM prompt preview (first 500 chars): {safe_prompt[:500]}...")
        
        # Debug: Check if Source URL is in retrieved chunks
        source_urls_found = []
        for chunk, _ in retrieved:
            chunk_url = extract_source_url(chunk.text)
            if chunk_url:
                source_urls_found.append(chunk_url)
        
        if source_urls_found:
            unique_urls = list(set(source_urls_found))
            logger.debug(f"✓ Found {len(unique_urls)} unique source URL(s) in {len(source_urls_found)} chunk(s): {unique_urls[:3]}")
            if top_chunk_source_url:
                logger.info(f"Top chunk source URL: {top_chunk_source_url}")
        else:
            logger.warning("✗ No 'Source:' URL found in any retrieved chunks")
        
        # Check if CHUNKS_USED instruction is in the prompt
        if "CHUNKS_USED" in safe_prompt:
            logger.debug("✓ CHUNKS_USED instruction found in prompt")
            # Find where it appears
            idx = safe_prompt.find("CHUNKS_USED")
            logger.debug(f"CHUNKS_USED found at position {idx}, context: {safe_prompt[max(0, idx-100):idx+200]}")
        else:
            logger.warning("✗ CHUNKS_USED instruction NOT found in prompt")
        
        # Generate answer using LLM
        try:
            logger.debug("Calling LLM to generate answer...")
            answer = self.llm_client.generate(
                prompt=safe_prompt,
                temperature=settings.LLM_TEMPERATURE,
                max_tokens=settings.LLM_MAX_TOKENS
            )
            
            logger.info(f"Generated answer (length: {len(answer)})")
            logger.debug(f"LLM answer (first 200 chars): {answer[:200]}...")
            logger.debug(f"LLM answer (last 200 chars): {answer[-200:]}")
            
            # Check if CHUNKS_USED is in the response
            if "CHUNKS_USED" in answer or "chunks_used" in answer.lower():
                logger.info("✓ LLM included CHUNKS_USED in response")
            else:
                logger.warning("✗ LLM did NOT include CHUNKS_USED in response")
            
            # Extract chunk numbers that LLM used from the answer
            used_chunk_indices = extract_used_chunks_from_answer(answer)
            
            # Filter sources to only include chunks that LLM actually used
            if used_chunk_indices:
                # Map chunk positions (1-indexed) to actual sources
                filtered_sources = []
                for idx in used_chunk_indices:
                    # idx is 1-indexed (1 = first chunk), convert to 0-indexed
                    if 1 <= idx <= len(sources):
                        filtered_sources.append(sources[idx - 1])
                
                logger.info(f"LLM identified {len(used_chunk_indices)} chunks used: {used_chunk_indices}")
                logger.info(f"Filtered sources from {len(sources)} to {len(filtered_sources)} based on LLM's chunk identification")
                sources = filtered_sources
                
                # Remove the CHUNKS_USED line from the answer
                import re as re_module
                answer = re_module.sub(r'CHUNKS_USED:.*', '', answer, flags=re_module.IGNORECASE).strip()
            
            # Post-process: Add "For more information" URL if not already present
            # Find the most relevant URL from retrieved chunks
            relevant_url = None
            
            if used_chunk_indices:
                # If LLM identified chunks, use URL from the FIRST chunk it listed (most relevant)
                # The LLM lists chunks in descending order of relevance, so first = most relevant
                first_used_chunk_idx = used_chunk_indices[0]  # First chunk in CHUNKS_USED
                if 1 <= first_used_chunk_idx <= len(retrieved):
                    chunk_idx = first_used_chunk_idx - 1  # Convert to 0-indexed
                    chunk, score = retrieved[chunk_idx]
                    relevant_url = extract_source_url(chunk.text)
                    if relevant_url:
                        logger.debug(f"Using URL from first LLM-identified chunk ({first_used_chunk_idx}): {relevant_url}")
                    else:
                        logger.debug(f"First LLM-identified chunk ({first_used_chunk_idx}) has no Source URL")
            else:
                # If no chunks identified, use URL from top-scoring chunk overall
                if retrieved and top_chunk_source_url:
                    relevant_url = top_chunk_source_url
                    logger.debug(f"Using URL from top-scoring chunk: {relevant_url}")
                elif retrieved:
                    # Fallback: extract from first chunk if top_chunk_source_url wasn't set
                    first_chunk, _ = retrieved[0]
                    relevant_url = extract_source_url(first_chunk.text)
                    if relevant_url:
                        logger.debug(f"Extracted URL from first chunk as fallback: {relevant_url}")
            
            # Add "For more information" line if URL found and not already in answer
            if relevant_url and "For more information" not in answer and "for more information" not in answer.lower():
                answer = answer.strip() + "\n\nFor more information, visit below WSU webpage:\n" + relevant_url
                logger.info(f"Added 'For more information' URL to answer: {relevant_url}")
            elif not relevant_url:
                logger.warning("No relevant URL found to add to answer")
            
            return RAGResponse(
                answer=answer,
                sources=sources,
                query=sanitized_query,
                num_chunks_retrieved=len(retrieved)
            )
        
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            # Security: Don't leak internal errors
            raise ValueError(
                "Failed to generate answer. Please try again or rephrase your question."
            ) from e


def answer_question(
    user_query: str,
    vector_store: ChromaVectorStore,
    embedding_model: EmbeddingModel,
    llm_client: Optional[LLMClient] = None
) -> Dict:
    """High-level convenience function to answer a question.
    
    Args:
        user_query: User's question
        vector_store: Initialized vector store
        embedding_model: Initialized embedding model
        llm_client: Optional LLM client
        
    Returns:
        Dictionary with 'answer' and 'sources' keys
        
    Example:
        >>> result = answer_question("What is the refund policy?", vs, emb)
        >>> print(result["answer"])
        >>> print(result["sources"])
    """
    pipeline = RAGPipeline(vector_store, embedding_model, llm_client)
    response = pipeline.answer_question(user_query)
    
    # Convert to dictionary for easy serialization
    return {
        "answer": response.answer,
        "sources": [asdict(source) for source in response.sources],
        "query": response.query,
        "num_chunks_retrieved": response.num_chunks_retrieved
    }

