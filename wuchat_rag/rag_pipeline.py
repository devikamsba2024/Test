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
        
        # Extract keywords for hybrid search (for reranking)
        keywords = extract_keywords_from_query(sanitized_query)
        logger.debug(f"Extracted keywords: {keywords}")
        
        # Use single query directly (no rewriting or expansion)
        query = sanitized_query
        
        logger.debug(f"Query: {sanitize_for_logging(query)}")
        
        # Detect list queries to adjust retrieval strategy
        query_lower = sanitized_query.lower()
        is_list_query = any(word in query_lower for word in ['list', 'what are', 'show me', 'which', 'name some', 'tell me about', 'some of'])
        
        # Set final retrieval count
        # Normal query: 40 chunks, List query: 60 chunks
        final_retrieval_k = settings.MAX_RETRIEVED_CHUNKS * 3 if is_list_query else settings.MAX_RETRIEVED_CHUNKS * 2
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
        query_embedding = self.embedding_model.embed([query])[0]
        retrieved = self.vector_store.retrieve(
            query_embedding=query_embedding,
            k=retrieval_k,
            score_threshold=settings.RETRIEVAL_SCORE_THRESHOLD,
            query_text=query,  # Same query for BM25
            use_bm25=settings.USE_HYBRID_SEARCH,
            precomputed_bm25_results=bm25_results
        )
        
        logger.debug(f"Retrieved {len(retrieved)} chunks with single query hybrid search")
        
        # Limit to final retrieval count (40 for normal, 60 for list queries)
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
        logger.debug(f"Before final limit ({settings.MAX_RETRIEVED_CHUNKS}): {len(retrieved)} chunks available")
        retrieved = retrieved[:settings.MAX_RETRIEVED_CHUNKS]
        
        logger.info(f"Retrieved {len(retrieved)} chunks after {len(retrieval_results)} retrieval strategies, reranking, and adjacent chunk inclusion")
        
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
        
        # Generate answer using LLM
        try:
            logger.debug("Calling LLM to generate answer...")
            answer = self.llm_client.generate(
                prompt=safe_prompt,
                temperature=settings.LLM_TEMPERATURE,
                max_tokens=settings.LLM_MAX_TOKENS
            )
            
            logger.info(f"Generated answer (length: {len(answer)})")
            logger.debug(f"LLM answer: {answer[:200]}..." if len(answer) > 200 else f"LLM answer: {answer}")
            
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

