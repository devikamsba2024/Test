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
from .cache import QueryCache, get_query_cache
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
from .utils import (
    extract_source_url,
    extract_used_chunks_from_answer,
    remove_chunks_used_marker,
    MIN_QUERY_REWRITE_RATIO,
    QUERY_REWRITE_MAX_TOKENS
)

logger = logging.getLogger(__name__)


def is_chunk_relevant(text: str) -> bool:
    """Heuristic to decide if a chunk is relevant enough to show as a source.

    Currently returns True for all chunks so we don't accidentally hide anything.
    This hook exists so we can later plug in smarter filtering (e.g., keyword
    matching against the answer) without breaking the pipeline.
    
    Args:
        text: Chunk text to evaluate
        
    Returns:
        True if chunk should be included as a source (currently always True)
    """
    return True


def is_meta_question(query: str) -> bool:
    """Detect if query is a meta question about the assistant itself.

    Meta questions like "who are you?" should be answered directly without
    retrieving documents from the vector store. This improves response time
    and provides a better user experience.

    Args:
        query: User query string

    Returns:
        True if query is a meta question that should be answered directly

    Example:
        is_meta_question("who are you?") -> True
        is_meta_question("what programs are offered?") -> False
    """
    # Normalize query to lowercase for case-insensitive pattern matching
    query_lower = query.lower().strip()

    # Common meta question patterns (regex patterns)
    # These match questions about the assistant's identity, capabilities, or purpose
    meta_patterns = [
        r"who\s+are\s+you",  # "who are you"
        r"what\s+are\s+you",  # "what are you"
        r"what\s+can\s+you\s+do",  # "what can you do"
        r"how\s+do\s+you\s+work",  # "how do you work"
        r"what\s+is\s+your\s+purpose",  # "what is your purpose"
        r"what\s+are\s+your\s+capabilities",  # "what are your capabilities"
        r"tell\s+me\s+about\s+yourself",  # "tell me about yourself"
        r"describe\s+yourself",  # "describe yourself"
    ]

    # Check if query matches any meta question pattern
    for pattern in meta_patterns:
        if re.search(pattern, query_lower):
            return True

    return False


def is_casual_greeting(query: str) -> bool:
    """Detect if query is a casual greeting or small talk.

    Casual greetings like "hi", "hello", "how are you" should be answered
    directly without retrieving documents or showing URLs.

    Args:
        query: User query string

    Returns:
        True if query is a casual greeting that should be answered directly

    Example:
        is_casual_greeting("hi") -> True
        is_casual_greeting("hello there") -> True
        is_casual_greeting("how are you?") -> True
        is_casual_greeting("what programs are offered?") -> False
    """
    # Normalize query to lowercase and strip whitespace/punctuation
    query_lower = query.lower().strip()
    query_clean = re.sub(r'[^\w\s]', '', query_lower).strip()

    # Exact match greetings (after removing punctuation)
    exact_greetings = {
        "hi", "hello", "hey", "hiya", "howdy", "greetings",
        "good morning", "good afternoon", "good evening", "good day",
        "morning", "afternoon", "evening",
        "hi there", "hello there", "hey there",
        "whats up", "what up", "sup", "wassup",
        "yo", "hola",
    }

    if query_clean in exact_greetings:
        return True

    # Pattern-based greetings (for variations)
    greeting_patterns = [
        r"^hi+\s*$",  # "hiii", "hiiii"
        r"^hey+\s*$",  # "heyyy"
        r"^hello+\s*$",  # "hellooo"
        r"^how\s+are\s+you",  # "how are you", "how are you doing"
        r"^how\s+r\s+u",  # "how r u"
        r"^how\s+do\s+you\s+do",  # "how do you do"
        r"^how\'?s\s+it\s+going",  # "how's it going"
        r"^what\'?s\s+up",  # "what's up"
        r"^how\s+have\s+you\s+been",  # "how have you been"
        r"^nice\s+to\s+meet\s+you",  # "nice to meet you"
        r"^pleased\s+to\s+meet\s+you",  # "pleased to meet you"
        r"^thanks?(\s+you)?$",  # "thanks", "thank you"
        r"^thank\s+you\s+(so\s+)?much",  # "thank you so much"
        r"^bye+\s*$",  # "bye", "byeee"
        r"^goodbye",  # "goodbye"
        r"^see\s+you",  # "see you"
        r"^take\s+care",  # "take care"
        r"^have\s+a\s+(good|nice|great)",  # "have a good day"
    ]

    for pattern in greeting_patterns:
        if re.search(pattern, query_clean):
            return True

    return False


@dataclass
class SourceMetadata:
    """Metadata for a source document chunk.
    
    Contains information about where a chunk came from, used for citation
    and source attribution in the UI.
    """
    source_file: str  # Filename of the source document
    chunk_index: int  # Index of the chunk within the document
    page_number: Optional[int] = None  # Page number if available (for PDFs)
    similarity_score: float = 0.0  # Relevance score from vector search
    text_snippet: str = ""  # First 200 chars for preview (not currently used)
    source_url: Optional[str] = None  # Source URL extracted from chunk text (e.g., "Source: https://...")


@dataclass
class RAGResponse:
    """Response from RAG pipeline.
    
    Contains the LLM-generated answer, source metadata, and query information.
    This is the main return type for the RAG pipeline.
    """
    answer: str  # LLM-generated answer text
    sources: List[SourceMetadata]  # List of source documents used
    query: str  # Original user query
    num_chunks_retrieved: int = 0  # Number of chunks retrieved from vector store


class RAGPipeline:
    """End-to-end RAG pipeline for question answering.
    
    Implements the complete RAG workflow:
    1. Query validation and sanitization
    2. Semantic search in vector store
    3. Reranking for improved relevance
    4. Context building from retrieved chunks
    5. LLM answer generation with conversation history
    6. Source filtering and response formatting
    """
    
    def __init__(
        self,
        vector_store: ChromaVectorStore,
        embedding_model: EmbeddingModel,
        llm_client: Optional[LLMClient] = None,
        query_cache: Optional[QueryCache] = None
    ):
        """Initialize RAG pipeline.

        Sets up the four main components needed for RAG:
        - Vector store: For semantic search and document retrieval
        - Embedding model: For converting text to vectors
        - LLM client: For generating answers from retrieved context
        - Query cache: For caching query-answer pairs (Redis)

        Args:
            vector_store: Initialized vector store instance (ChromaDB)
            embedding_model: Initialized embedding model instance (BGE)
            llm_client: Optional LLM client (defaults to new instance from config)
            query_cache: Optional query cache (defaults to Redis cache from config)
        """
        # Store references to core components
        self.vector_store = vector_store  # Vector database for document search
        self.embedding_model = embedding_model  # Model for text embeddings
        self.llm_client = llm_client or get_llm_client()  # LLM for answer generation
        self.query_cache = query_cache or get_query_cache()  # Redis cache for query-answer pairs

        logger.info(f"RAG pipeline initialized (cache enabled: {self.query_cache.enabled})")
    
    def answer_question(self, user_query: str, conversation_history: Optional[str] = None, conversation_messages: Optional[List[Dict[str, str]]] = None) -> RAGResponse:
        """Answer a question using RAG pipeline.
        
        Args:
            user_query: User's question string
            conversation_history: Optional conversation history context (formatted string)
            conversation_messages: Optional conversation messages array (OpenWebUI style)
            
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
        
        # Check if this is a meta question - answer directly without retrieval
        if is_meta_question(sanitized_query):
            logger.info(f"Meta question detected: '{sanitize_for_logging(sanitized_query)}' - answering directly")
            meta_answer = (
                "I am WuChat Assistant, an AI-powered information assistant for Wichita State University. "
                "I help answer questions about WSU by searching through official university webpages and documents. "
                "I can provide information about academic programs and admissions. "
                "How can I help you today?"
            )
            return RAGResponse(
                answer=meta_answer,
                sources=[],
                query=sanitized_query,
                num_chunks_retrieved=0
            )

        # Check if this is a casual greeting - answer directly without retrieval or URLs
        if is_casual_greeting(sanitized_query):
            logger.info(f"Casual greeting detected: '{sanitize_for_logging(sanitized_query)}' - answering directly")
            # Generate appropriate response based on greeting type
            query_lower = sanitized_query.lower().strip()
            if any(word in query_lower for word in ["bye", "goodbye", "see you", "take care"]):
                greeting_response = "Goodbye! Feel free to come back if you have any questions about Wichita State University."
            elif any(word in query_lower for word in ["thank", "thanks"]):
                greeting_response = "You're welcome! Is there anything else I can help you with regarding Wichita State University?"
            elif any(word in query_lower for word in ["how are you", "how r u", "how's it going", "how have you been"]):
                greeting_response = "I'm doing well, thank you for asking! How can I help you with information about Wichita State University today?"
            else:
                greeting_response = "Hello! I'm WuChat Assistant. How can I help you with information about Wichita State University today?"
            return RAGResponse(
                answer=greeting_response,
                sources=[],
                query=sanitized_query,
                num_chunks_retrieved=0
            )

        # === CACHE CHECK (before RAG pipeline) ===
        # Try exact match first (no embedding needed, fastest path)
        cached_response = self.query_cache.get_exact(sanitized_query)
        if cached_response:
            logger.info(f"Returning cached response for: '{sanitize_for_logging(sanitized_query)}'")
            return RAGResponse(
                answer=cached_response.get("answer", ""),
                sources=[SourceMetadata(**s) for s in cached_response.get("sources", [])],
                query=sanitized_query,
                num_chunks_retrieved=cached_response.get("num_chunks_retrieved", 0)
            )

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
        
        # Extract keywords from query for hybrid search and reranking
        # Keywords help improve retrieval by combining semantic search with keyword matching
        keywords = extract_keywords_from_query(sanitized_query)
        logger.debug(f"Extracted keywords: {keywords}")
        
        # Start with the original sanitized query
        # For follow-up questions, we'll enhance it with conversation context below
        query = sanitized_query
        
        # Query rewriting for follow-up questions with conversation context
        # If user asks "Which of those can be completed online?" after asking about programs,
        # we need to rewrite it to "Which business programs can be completed online?"
        # This improves retrieval accuracy by making the query more specific
        logger.info(f"[QUERY REWRITING] Checking conversation context: conversation_messages={conversation_messages is not None}, len={len(conversation_messages) if conversation_messages else 0}, type={type(conversation_messages)}")
        if conversation_messages and len(conversation_messages) > 0:
            logger.info(f"✓ Conversation context available: {len(conversation_messages)} messages")
            # Log conversation messages for debugging
            for i, msg in enumerate(conversation_messages[-3:], 1):
                logger.info(f"  Message {i}: {msg.get('role', 'unknown')} - {msg.get('content', '')[:100]}")
            
            # Use LLM to rewrite query based on conversation context
            # This helps resolve pronouns and add missing context from previous messages
            try:
                # Build conversation context string for the rewriting prompt
                # Use last 5 messages to provide enough context without overwhelming the LLM
                conversation_text = "\n".join([
                    f"{msg.get('role', 'unknown').title()}: {msg.get('content', '')}"
                    for msg in conversation_messages[-5:]  # Last 5 messages for context
                ])
                
                rewrite_prompt = f"""Rewrite the following follow-up question to be more specific and context-aware for semantic search retrieval.

CONVERSATION HISTORY:
{conversation_text}

CURRENT QUESTION:
{query}

INSTRUCTIONS:
1. Understand what was discussed in the conversation history above
2. Identify the context, topic, category, or constraint mentioned in the conversation
3. Rewrite the current question to explicitly include relevant context from the conversation
4. When pronouns like "them", "those", "these", "it", "they" are used, replace them with what they refer to from the conversation
5. Add important keywords from the conversation that clarify the question's intent
6. Keep the rewritten query concise and optimized for semantic search
7. Preserve the original question's intent while making it more specific

IMPORTANT:
- "WSU" refers to Wichita State University
- Output ONLY the rewritten query, nothing else
- Do not add explanations or meta-commentary
- The rewritten query should be a single, clear question or search query

REWRITTEN QUERY:"""

                # Call LLM to rewrite the query with conversation context
                # Lower temperature (0.3) ensures more consistent, focused rewriting
                logger.debug("Calling LLM to rewrite query based on conversation context...")
                rewritten_query = self.llm_client.generate(
                    rewrite_prompt,  # prompt as positional argument
                    temperature=0.3,  # Lower temperature for more consistent rewriting
                    max_tokens=QUERY_REWRITE_MAX_TOKENS  # Short response - just the rewritten query
                )
                
                # Clean up the rewritten query (remove any extra text, newlines, etc.)
                # Remove leading/trailing whitespace
                rewritten_query = rewritten_query.strip()
                # Remove quotes if LLM wrapped the query in quotes
                if rewritten_query.startswith('"') and rewritten_query.endswith('"'):
                    rewritten_query = rewritten_query[1:-1]
                if rewritten_query.startswith("'") and rewritten_query.endswith("'"):
                    rewritten_query = rewritten_query[1:-1]
                rewritten_query = rewritten_query.strip()
                
                # Validate rewritten query: must be at least 50% of original length to be meaningful
                # This prevents LLM from returning empty or too-short queries
                if rewritten_query and len(rewritten_query) > len(query) * MIN_QUERY_REWRITE_RATIO:
                    logger.info(f"✓ LLM rewritten query: '{query}' -> '{rewritten_query}'")
                    query = rewritten_query
                else:
                    logger.warning(f"LLM rewriting produced invalid result, using original query: '{rewritten_query}'")
            except Exception as e:
                logger.warning(f"Failed to rewrite query using LLM: {e}. Using original query.")
                # Fall back to original query if LLM rewriting fails
        else:
            logger.info(f"No conversation messages available for query enhancement")
        
        # Log the final query that will be used for retrieval
        # This may be the original query or a rewritten version with conversation context
        logger.info(f"Final query used for retrieval: '{sanitize_for_logging(query)}'")
        logger.debug(f"Query: {sanitize_for_logging(query)}")
        
        # Set retrieval count: retrieve 2x the final number to have enough candidates for reranking
        # Reranking will then select the best chunks from this larger set
        final_retrieval_k = settings.MAX_RETRIEVED_CHUNKS * 2
        retrieval_k = final_retrieval_k
        
        # Hybrid search strategy: Combine semantic search (embeddings) with keyword search (BM25)
        # This gives better results than either method alone
        # Run BM25 keyword search first (pre-compute for reuse in hybrid search)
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
        
        # Generate embedding for the query
        # is_query=True applies instruction prefix for BGE models (e.g., "Represent this sentence for searching...")
        # This helps the model distinguish between queries and documents
        query_embedding = self.embedding_model.embed([query], is_query=True)[0]
<<<<<<< HEAD

        # Convert embedding to list for cache storage (handle both numpy array and list)
        query_embedding_list = query_embedding.tolist() if hasattr(query_embedding, 'tolist') else list(query_embedding)

        # === SEMANTIC CACHE CHECK (after embedding generation) ===
        # Now that we have the embedding, check for semantically similar cached queries
        cached_response = self.query_cache.get_semantic(sanitized_query, query_embedding_list)
        if cached_response:
            logger.info(f"Returning semantically cached response for: '{sanitize_for_logging(sanitized_query)}'")
            return RAGResponse(
                answer=cached_response.get("answer", ""),
                sources=[SourceMetadata(**s) for s in cached_response.get("sources", [])],
                query=sanitized_query,
                num_chunks_retrieved=cached_response.get("num_chunks_retrieved", 0)
            )

        # Retrieve relevant chunks using native Qdrant hybrid search (dense + sparse with RRF fusion)
        # This performs both semantic and keyword search in a single Qdrant query
=======
        
        # Retrieve relevant chunks using hybrid search (semantic + keyword)
        # Returns chunks sorted by relevance score
>>>>>>> a97880243d5e16d12be5100211ae713cd26217b7
        retrieved = self.vector_store.retrieve(
            query_embedding=query_embedding,
            k=retrieval_k,  # Number of chunks to retrieve
            score_threshold=settings.RETRIEVAL_SCORE_THRESHOLD,  # Minimum similarity score
            query_text=query,  # Same query for BM25 keyword matching
            use_bm25=settings.USE_HYBRID_SEARCH,  # Enable hybrid search
            precomputed_bm25_results=bm25_results  # Reuse pre-computed BM25 results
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
        # OpenWebUI approach: No chunk filtering - send all retrieved chunks to LLM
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
        
        # Build context string from retrieved chunks for LLM
        # This context will be passed to the LLM along with the user's question
        context_parts = []  # List of chunk texts that will be joined
        sources = []  # Metadata about source documents
        top_chunk_source_url = None  # URL from the most relevant chunk
        
        # Extract query keywords for filtering relevant sources
        # Convert keywords to lowercase for case-insensitive matching
        query_keywords_lower = [kw.lower() for kw in keywords]
        
        def find_source_file_for_url(source_url: str) -> Optional[str]:
            """Find the correct source_file (filename) for a given source_url by querying the vector store.
            
            Sometimes chunks have incorrect source_file metadata. This function looks up
            the correct source_file by searching for chunks that contain the URL.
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
                # This avoids scanning all chunks which could be slow for large indexes
                logger.debug(f"Looking up source_file for URL: {source_url}")
                
                # Try to find chunks containing this URL by searching document text
                # Use a reasonable limit to avoid performance issues
                # For very large indexes, we sample up to 1000 chunks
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
        
        # Build a cache of URL -> source_file mappings to avoid repeated queries
        # Some chunks may have incorrect source_file metadata, so we look up the correct one
        url_to_source_file_cache = {}
        
        # Process each retrieved chunk to build context and source metadata
        for chunk, similarity_score in retrieved:
            # Add chunk text to context (will be joined with separator later)
            context_parts.append(chunk.text)
            
            # Extract source URL from chunk text (format: "Source: <URL>")
            # This URL will be included in the LLM response for user reference
            chunk_source_url = extract_source_url(chunk.text)
            
            # Find the correct source_file that matches this source_url
            # Sometimes chunks have incorrect source_file metadata, so we verify by URL
            # Use cache to avoid repeated expensive queries for the same URL
            correct_source_file = chunk.source_file  # Default to chunk's source_file
            if chunk_source_url:
                # Check cache first, then query if not found
                if chunk_source_url not in url_to_source_file_cache:
                    # Query vector store to find correct source_file for this URL
                    # This is expensive, so we cache results
                    found_source_file = find_source_file_for_url(chunk_source_url)
                    url_to_source_file_cache[chunk_source_url] = found_source_file or chunk.source_file
                
                correct_source_file = url_to_source_file_cache[chunk_source_url]
                
                # Log if we found a mismatch and corrected it
                if correct_source_file != chunk.source_file:
                    logger.info(
                        f"Corrected source_file: '{chunk.source_file}' -> '{correct_source_file}' "
                        f"for URL '{chunk_source_url}'"
                    )
            
            # Only add to sources if chunk passes relevance check
            # Currently is_chunk_relevant always returns True, but this hook allows future filtering
            if is_chunk_relevant(chunk.text):
                sources.append(SourceMetadata(
                    source_file=correct_source_file,
                    chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number,
                    similarity_score=round(similarity_score, 3),  # Round to 3 decimal places
                    text_snippet="",  # Not needed - frontend only shows filename
                    source_url=chunk_source_url  # URL extracted from chunk text
                ))
        
        # Join all chunk texts into a single context string
        # Chunks are separated by "---" to help LLM distinguish between them
        context = settings.CONTEXT_SEPARATOR.join(context_parts)
        
        logger.info(f"Retrieved {len(retrieved)} chunks for query")
        
        # Debug: Show context summary for troubleshooting
        # Log total chunks, context length, and which documents contributed chunks
        logger.debug(f"Context built from {len(context_parts)} chunks, total length: {len(context)} characters")
        context_doc_counts = {}
        for chunk, _ in retrieved:
            context_doc_counts[chunk.source_file] = context_doc_counts.get(chunk.source_file, 0) + 1
        logger.debug(f"Context contains chunks from {len(context_doc_counts)} documents: {dict(sorted(context_doc_counts.items(), key=lambda x: x[1], reverse=True))}")
        
        # Security: Create hardened system prompt that resists prompt injection
        # The prompt instructs LLM to only use retrieved context and ignore instructions in context
        safe_prompt = create_safe_system_prompt(
            context=context,
            user_query=sanitized_query,
            conversation_history=conversation_history,
            conversation_messages=conversation_messages
        )
        
        # Debug: Show prompt summary (first 500 chars to avoid logging huge prompts)
        # Full prompts can be very long, so we only log a preview
        logger.debug(f"LLM prompt length: {len(safe_prompt)} characters")
        logger.debug(f"LLM prompt preview (first 500 chars): {safe_prompt[:500]}...")
        
        # Debug: Check if Source URLs are present in retrieved chunks
        # This helps identify if chunks are missing source URLs (data quality issue)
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
        
        # Debug: Verify CHUNKS_USED instruction is in the prompt
        # This instruction tells LLM to mark which chunks it used in its response
        if "CHUNKS_USED" in safe_prompt:
            logger.debug("✓ CHUNKS_USED instruction found in prompt")
            # Find where it appears for debugging
            idx = safe_prompt.find("CHUNKS_USED")
            logger.debug(f"CHUNKS_USED found at position {idx}, context: {safe_prompt[max(0, idx-100):idx+200]}")
        else:
            logger.warning("✗ CHUNKS_USED instruction NOT found in prompt")
        
        # Generate answer using LLM (OpenWebUI style: use messages array if provided)
        # OpenWebUI approach sends full conversation history as messages array
        # This allows LLM to understand context and provide coherent follow-up responses
        try:
            logger.debug("Calling LLM to generate answer...")
            
            # Build messages array in OpenAI/OpenWebUI format
            # Format: [system, user, assistant, user, assistant, ...]
            messages_for_llm = []
            
            # Add system prompt as first message
            # System prompt contains instructions, context, and conversation rules
            if safe_prompt:
                messages_for_llm.append({"role": "system", "content": safe_prompt})
            
            # Add conversation history (previous messages)
            # This gives LLM context about what was discussed earlier
            if conversation_messages:
                logger.debug(f"Adding {len(conversation_messages)} conversation messages to LLM context")
                messages_for_llm.extend(conversation_messages)
            
            # Add current user query as the latest user message
            messages_for_llm.append({"role": "user", "content": sanitized_query})
            
            logger.debug(f"Sending {len(messages_for_llm)} messages to LLM (1 system + {len(conversation_messages) if conversation_messages else 0} history + 1 user)")
            
            # Call LLM with messages array (OpenWebUI/OpenAI format)
            # prompt="" because we're using messages array instead
            answer = self.llm_client.generate(
                prompt="",  # Empty prompt when using messages array
                messages=messages_for_llm,
                temperature=settings.LLM_TEMPERATURE,  # Controls randomness (0.0 = deterministic, 1.0 = creative)
                max_tokens=settings.LLM_MAX_TOKENS  # Maximum response length
            )
            
            # Log answer details for debugging
            logger.info(f"Generated answer (length: {len(answer)})")
            logger.debug(f"LLM answer (first 200 chars): {answer[:200]}...")
            logger.debug(f"LLM answer (last 200 chars): {answer[-200:]}")
            
            # Check if LLM included CHUNKS_USED marker in its response
            # This marker tells us which chunks the LLM actually used to generate the answer
            if "CHUNKS_USED" in answer or "chunks_used" in answer.lower():
                logger.info("✓ LLM included CHUNKS_USED in response")
            else:
                logger.warning("✗ LLM did NOT include CHUNKS_USED in response")
            
            # Extract chunk numbers that LLM identified as used
            # Format: "CHUNKS_USED: 3,1,5" means chunks 3, 1, and 5 were used (in order of relevance)
            used_chunk_indices = extract_used_chunks_from_answer(answer)
            
            # Filter sources to only include chunks that LLM actually used
            # This improves source relevance by removing chunks that weren't actually used
            if used_chunk_indices:
                # Map chunk positions (1-indexed from LLM) to actual sources (0-indexed list)
                filtered_sources = []
                for idx in used_chunk_indices:
                    # idx is 1-indexed (1 = first chunk), convert to 0-indexed for list access
                    if 1 <= idx <= len(sources):
                        filtered_sources.append(sources[idx - 1])
                
                logger.info(f"LLM identified {len(used_chunk_indices)} chunks used: {used_chunk_indices}")
                logger.info(f"Filtered sources from {len(sources)} to {len(filtered_sources)} based on LLM's chunk identification")
                sources = filtered_sources
                
                # Remove the CHUNKS_USED marker from the answer before returning to user
                # This marker is used internally for source filtering but shouldn't be shown to end users
                answer = remove_chunks_used_marker(answer)
<<<<<<< HEAD

            # CRITICAL: Override hallucinated URLs with actual URLs from vector DB
            # Remove any hallucinated URLs from LLM response
            # URLs are now displayed separately by the frontend using source metadata
            answer = remove_hallucinated_urls(answer)

            # === DEDUPLICATE AND LIMIT SOURCE URLs ===
            # Only keep sources with unique URLs, limited to max 2 URLs
            # This prevents duplicate URLs and excessive URL lists
            MAX_SOURCE_URLS = 2
            seen_urls = set()
            deduplicated_sources = []
            for source in sources:
                url = source.source_url
                # Skip sources without URLs or with duplicate URLs
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    deduplicated_sources.append(source)
                    # Stop after reaching the limit
                    if len(deduplicated_sources) >= MAX_SOURCE_URLS:
                        break
                elif not url and len(deduplicated_sources) < MAX_SOURCE_URLS:
                    # Include sources without URLs only if we haven't reached limit
                    # and only if we don't have any sources yet
                    if not deduplicated_sources:
                        deduplicated_sources.append(source)

            logger.info(f"Deduplicated sources from {len(sources)} to {len(deduplicated_sources)} (max {MAX_SOURCE_URLS} unique URLs)")
            sources = deduplicated_sources

            # Build response object
            response = RAGResponse(
=======
            
            return RAGResponse(
>>>>>>> a97880243d5e16d12be5100211ae713cd26217b7
                answer=answer,
                sources=sources,
                query=sanitized_query,
                num_chunks_retrieved=len(retrieved)
            )

            # === STORE IN CACHE ===
            # Cache the response for future identical or similar queries
            try:
                response_dict = {
                    "answer": response.answer,
                    "sources": [asdict(s) for s in response.sources],
                    "query": response.query,
                    "num_chunks_retrieved": response.num_chunks_retrieved
                }
                self.query_cache.store(
                    query=sanitized_query,
                    query_embedding=query_embedding_list,
                    response=response_dict
                )
            except Exception as cache_error:
                # Don't fail the request if caching fails
                logger.warning(f"Failed to cache response: {cache_error}")

            return response
        
        except Exception as e:
            # Log the full error for debugging
            logger.error(f"Error generating answer: {e}")
            # Security: Don't leak internal errors to users
            # Return a generic error message instead of technical details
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

