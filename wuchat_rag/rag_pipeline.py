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
from .query_enhancement import enhance_query_for_retrieval, create_query_variations
from .query_rewriting import rewrite_query_with_llm, generate_paraphrased_queries
from .reranking import (
    rerank_with_reciprocal_rank_fusion,
    rerank_with_keyword_boost,
    rerank_with_best_method,
    extract_keywords_from_query
)

logger = logging.getLogger(__name__)


@dataclass
class SourceMetadata:
    """Metadata for a source document chunk."""
    source_file: str
    chunk_index: int
    page_number: Optional[int] = None
    similarity_score: float = 0.0
    text_snippet: str = ""  # First 200 chars for preview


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
        
        # Extract keywords for hybrid search
        keywords = extract_keywords_from_query(sanitized_query)
        logger.debug(f"Extracted keywords: {keywords}")
        
        # Optional: LLM-based query rewriting
        rewritten_query = sanitized_query
        if settings.USE_QUERY_REWRITING:
            rewritten_query = rewrite_query_with_llm(
                sanitized_query,
                llm_client=self.llm_client,
                use_rewriting=settings.USE_QUERY_REWRITING
            )
        
        # Prepare queries for retrieval
        # Strategy: Multiple semantic queries (paraphrased) + Enhanced BM25 query
        
        # For semantic search: Generate 2 smart queries using strategic decomposition and expansion
        # This is more efficient and targeted than simple paraphrasing
        if settings.USE_QUERY_REWRITING:
            from .query_rewriting import generate_smart_queries
            semantic_queries = generate_smart_queries(
                rewritten_query if rewritten_query != sanitized_query else sanitized_query,
                llm_client=self.llm_client,
                num_queries=2  # Reduced from 3 to 2 for efficiency
            )
        else:
            semantic_queries = [sanitized_query]
        
        # For BM25 keyword search: Use enhanced query with smart synonym expansion
        # If user says "degree", add "programs" (and vice versa)
        bm25_query = enhance_query_for_retrieval(
            semantic_queries[0],  # Use first semantic query as base
            use_expansion=settings.USE_QUERY_EXPANSION
        ) if settings.USE_QUERY_EXPANSION else semantic_queries[0]
        
        logger.debug(f"Query processing: {sanitize_for_logging(sanitized_query)}")
        logger.debug(f"Semantic queries ({len(semantic_queries)}): {[sanitize_for_logging(q) for q in semantic_queries]}")
        if bm25_query != semantic_queries[0]:
            logger.debug(f"BM25 query (with synonyms): {sanitize_for_logging(bm25_query)}")
        
        # Detect list queries to adjust retrieval strategy
        query_lower = sanitized_query.lower()
        is_list_query = any(word in query_lower for word in ['list', 'what are', 'show me', 'which', 'name some', 'tell me about', 'some of'])
        
        # Set final retrieval count (exact number we want)
        # Normal query: 40 chunks, List query: 60 chunks
        final_retrieval_k = settings.MAX_RETRIEVED_CHUNKS * 3 if is_list_query else settings.MAX_RETRIEVED_CHUNKS * 2
        
        # For individual queries, retrieve slightly more to account for deduplication
        # With 3 semantic queries + 1 BM25, we need some buffer for RRF deduplication
        # Retrieve k per query, which gives us ~3k-4k chunks before deduplication
        # After RRF and deduplication, we'll get approximately k chunks
        retrieval_k = final_retrieval_k
        
        # Strategy: Multiple semantic queries + BM25 with enhanced query
        retrieval_results = []
        
        # Run BM25 search ONCE (same query for all semantic queries)
        # This avoids running BM25 3 times with identical queries
        # Retrieve k chunks (not k * 2) to reduce over-retrieval
        bm25_results = None
        if settings.USE_HYBRID_SEARCH:
            try:
                from wuchat_rag.vectorstore import BM25_AVAILABLE
                if BM25_AVAILABLE:
                    bm25_results = self.vector_store._bm25_search(bm25_query, k=retrieval_k)
                    logger.debug(f"BM25 search (run once): {len(bm25_results) if bm25_results else 0} results")
            except Exception as e:
                logger.warning(f"BM25 search failed: {e}")
                bm25_results = None
        
        # Retrieve with each paraphrased semantic query
        for semantic_query in semantic_queries:
            query_embedding = self.embedding_model.embed([semantic_query])[0]
            retrieved = self.vector_store.retrieve(
                query_embedding=query_embedding,  # Clean paraphrased query for semantic search
                k=retrieval_k,
                score_threshold=settings.RETRIEVAL_SCORE_THRESHOLD,
                query_text=bm25_query,  # Enhanced query for BM25 keyword search (same for all)
                use_bm25=settings.USE_HYBRID_SEARCH,
                precomputed_bm25_results=bm25_results  # Pass pre-computed BM25 results
            )
            if retrieved:
                retrieval_results.append(retrieved)
        
        # If no results from paraphrased queries, try original as fallback
        if not retrieval_results:
            query_embedding_original = self.embedding_model.embed([sanitized_query])[0]
            retrieved_original = self.vector_store.retrieve(
                query_embedding=query_embedding_original,
                k=retrieval_k,
                score_threshold=settings.RETRIEVAL_SCORE_THRESHOLD,
                query_text=bm25_query,
                use_bm25=settings.USE_HYBRID_SEARCH,
                precomputed_bm25_results=bm25_results  # Reuse pre-computed BM25 results
            )
            if retrieved_original:
                retrieval_results.append(retrieved_original)
        
        # Combine and rerank results
        if not retrieval_results:
            retrieved = []
        elif len(retrieval_results) == 1:
            retrieved = retrieval_results[0]
        else:
            # Use RRF reranking for multiple result sets
            if settings.USE_RERANKING:
                retrieved = rerank_with_reciprocal_rank_fusion(retrieval_results)
                logger.debug(f"RRF reranking applied to {len(retrieval_results)} result sets")
            else:
                # Simple combination: merge and deduplicate
                all_retrieved = {}
                for result_set in retrieval_results:
                    for chunk, score in result_set:
                        chunk_id = f"{chunk.source_file}_{chunk.chunk_index}"
                        if chunk_id not in all_retrieved or score > all_retrieved[chunk_id][1]:
                            all_retrieved[chunk_id] = (chunk, score)
                retrieved = list(all_retrieved.values())
                retrieved.sort(key=lambda x: x[1], reverse=True)
        
        # Limit to final retrieval count (40 for normal, 60 for list queries)
        if retrieved:
            retrieved = retrieved[:final_retrieval_k]
            logger.debug(f"Limited results to {len(retrieved)} chunks (final_retrieval_k={final_retrieval_k})")
        
        # Semantic reranking with model (or keyword boost fallback)
        if settings.USE_RERANKING and retrieved:
            # Use reranker model if available, otherwise keyword boost
            # Dynamically set reranker top K based on available chunks
            # This ensures we rerank all chunks, not just a fixed number
            reranker_top_k = min(settings.RERANKER_TOP_K, len(retrieved))
            retrieved = rerank_with_best_method(
                query=sanitized_query,
                chunks=retrieved,
                query_keywords=keywords,
                top_k=reranker_top_k
            )
            logger.debug(f"Semantic reranking applied (model or keyword boost) - reranked {reranker_top_k} chunks")
        
        # Ensure document diversity for list queries
        # For queries asking for lists, ensure we get chunks from list-heavy documents
        if is_list_query and retrieved:
            # Identify list-heavy documents (e.g., Degree-Programs.md)
            list_documents = ['Degree-Programs', 'programs', 'listing']
            
            # Separate chunks from list documents vs others
            list_chunks = [r for r in retrieved if any(doc in r[0].source_file for doc in list_documents)]
            other_chunks = [r for r in retrieved if not any(doc in r[0].source_file for doc in list_documents)]
            
            # Target: 5-10 chunks from list documents (enough for representative sample)
            target_list_chunks = min(10, max(5, len(list_chunks)))  # Aim for 5-10, but don't exceed available
            
            # If we have list chunks, prioritize them
            if list_chunks:
                # Take up to target_list_chunks from list documents
                selected_list_chunks = sorted(list_chunks, key=lambda x: x[1], reverse=True)[:target_list_chunks]
                
                # Fill remaining slots with other chunks
                remaining_slots = max(0, settings.MAX_RETRIEVED_CHUNKS - len(selected_list_chunks))
                selected_other_chunks = sorted(other_chunks, key=lambda x: x[1], reverse=True)[:remaining_slots]
                
                # Combine: list chunks first (they're more relevant for list queries)
                retrieved = selected_list_chunks + selected_other_chunks
                
                logger.debug(
                    f"Document diversity applied for list query: "
                    f"{len(selected_list_chunks)} list chunks, {len(selected_other_chunks)} other chunks"
                )
        
        # Document-level retrieval: Include adjacent chunks for relevant documents
        # When chunk 0 (or early chunks) from a document is retrieved, also include adjacent chunks
        if retrieved:
            adjacent_chunks = []
            processed_docs = set()  # Track documents we've already processed
            
            for chunk, score in retrieved[:settings.MAX_RETRIEVED_CHUNKS]:  # Only check top chunks
                doc_key = chunk.source_file
                
                # Only process if this is chunk 0 or chunk 1 (header/early content)
                # and we haven't processed this document yet
                if chunk.chunk_index <= 1 and doc_key not in processed_docs:
                    processed_docs.add(doc_key)
                    
                    # For chunk 0, include chunk 1 (and maybe chunk 2)
                    # For chunk 1, include chunk 2
                    adjacent_indices = []
                    if chunk.chunk_index == 0:
                        adjacent_indices = [1, 2]  # Include next 2 chunks
                    elif chunk.chunk_index == 1:
                        adjacent_indices = [2]  # Include next chunk
                    
                    # Fetch adjacent chunks
                    for adj_idx in adjacent_indices:
                        adj_chunk = self.vector_store.get_chunk_by_index(doc_key, adj_idx)
                        if adj_chunk:
                            # Give adjacent chunks a slightly lower score (80% of original)
                            # but still high enough to be considered
                            adj_score = score * 0.8
                            adjacent_chunks.append((adj_chunk, adj_score))
                            logger.debug(
                                f"Added adjacent chunk {adj_idx} from {doc_key} "
                                f"(original chunk {chunk.chunk_index} score: {score:.3f})"
                            )
            
            # Add adjacent chunks to retrieved list
            if adjacent_chunks:
                # Combine and deduplicate
                existing_chunk_ids = {
                    f"{chunk.source_file}_{chunk.chunk_index}" 
                    for chunk, _ in retrieved
                }
                
                for adj_chunk, adj_score in adjacent_chunks:
                    adj_id = f"{adj_chunk.source_file}_{adj_chunk.chunk_index}"
                    if adj_id not in existing_chunk_ids:
                        retrieved.append((adj_chunk, adj_score))
                        existing_chunk_ids.add(adj_id)
                        logger.debug(f"Added adjacent chunk {adj_chunk.chunk_index} from {adj_chunk.source_file}")
                
                # Re-sort by score after adding adjacent chunks
                retrieved.sort(key=lambda x: x[1], reverse=True)
                logger.info(f"Added {len(adjacent_chunks)} adjacent chunks from relevant documents")
        
        # Limit to top k results after reranking and adjacent chunk inclusion
        retrieved = retrieved[:settings.MAX_RETRIEVED_CHUNKS]
        
        logger.info(f"Retrieved {len(retrieved)} chunks after {len(retrieval_results)} retrieval strategies, reranking, and adjacent chunk inclusion")
        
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
        
        for chunk, similarity_score in retrieved:
            context_parts.append(chunk.text)
            sources.append(SourceMetadata(
                source_file=chunk.source_file,
                chunk_index=chunk.chunk_index,
                page_number=chunk.page_number,
                similarity_score=round(similarity_score, 3),
                text_snippet=chunk.text[:200] + "..." if len(chunk.text) > 200 else chunk.text
            ))
            
            # Extract source URL from top chunk (first chunk) for insufficient context cases
            if top_chunk_source_url is None and chunk.text:
                source_pattern = r'Source:\s*(https?://[^\s\)]+|www\.[^\s\)]+)'
                source_match = re.search(source_pattern, chunk.text, re.IGNORECASE)
                if source_match:
                    top_chunk_source_url = source_match.group(1)
                    if top_chunk_source_url.startswith('www.'):
                        top_chunk_source_url = 'https://' + top_chunk_source_url
        
        context = settings.CONTEXT_SEPARATOR.join(context_parts)
        
        logger.info(f"Retrieved {len(retrieved)} chunks for query")
        
        # Security: Create hardened system prompt
        safe_prompt = create_safe_system_prompt(
            context=context,
            user_query=sanitized_query,
            top_chunk_source_url=top_chunk_source_url
        )
        
        # Generate answer using LLM
        try:
            logger.debug("Calling LLM to generate answer...")
            answer = self.llm_client.generate(
                prompt=safe_prompt,
                temperature=settings.LLM_TEMPERATURE,
                max_tokens=settings.LLM_MAX_TOKENS
            )
            
            logger.info(f"Generated answer (length: {len(answer)})")
            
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

