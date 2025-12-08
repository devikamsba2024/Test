# Retrieval Best Practices

This document explains the best practices for accurate and relevant retrieval in the WuChat RAG system.

---

## Core Principles

### 1. **Semantic Search: Use Clean, Meaningful Queries**

**Why:**
- Semantic embeddings (sentence-transformers) understand synonyms naturally
- "program" and "degree" are semantically similar in embedding space
- Adding synonyms can dilute the query focus

**Best Practice:**
- Use rewritten query (if available) or original query for semantic embeddings
- Keep queries semantically meaningful
- Let embeddings handle semantic similarity

**Example:**
```
✅ Good: "arts programs WSU" → Clean semantic query
❌ Bad: "arts programs WSU program programs degree degrees" → Diluted query
```

### 2. **BM25 Keyword Search: Use Enhanced Queries**

**Why:**
- BM25 needs exact keyword matches
- Documents might use "degree programs" while query says "programs"
- Synonym expansion helps keyword matching

**Best Practice:**
- Use enhanced query (with synonyms) for BM25
- Replace terms intelligently: "programs" → "programs degrees" (not append)
- Helps match documents with different terminology

**Example:**
```
Query: "arts programs"
BM25 query: "arts programs degrees" (helps match "degree programs")
```

### 3. **Hybrid Search: Combine Semantic + BM25**

**Why:**
- Semantic search: Understands meaning and context
- BM25: Catches exact keyword matches
- Together: Better recall and precision

**Current Configuration:**
- 60% semantic score + 40% BM25 score
- Balanced approach for accuracy

### 4. **Query Rewriting: Expand Abbreviations**

**Why:**
- Abbreviations like "MS" need expansion for better matching
- "MS Business Analytics" → "Master of Science in Business Analytics"
- Helps both semantic and keyword search

**Best Practice:**
- Use LLM rewriting to expand abbreviations intelligently
- Keep queries general for list questions
- Focus on core intent

### 5. **Reranking: Improve Precision**

**Why:**
- Initial retrieval gets many candidates
- Reranking refines to most relevant chunks
- Uses dedicated reranker model (BGE) or keyword boost

**Best Practice:**
- Always use reranking (enabled by default)
- Reranker model is more accurate than keyword boost
- Falls back to keyword boost if model unavailable

---

## Current Implementation

### Query Processing Flow

1. **Original Query:** User's question
   ```
   "what are the programs offered in ARTs by WSU?"
   ```

2. **Abbreviation Expansion:** Expand abbreviations
   ```
   "what are the programs offered in arts by WSU?"
   ```

3. **Query Rewriting (LLM):** Simplify and expand
   ```
   "arts programs WSU" or "arts degree programs"
   ```

4. **Query Separation:**
   - **Semantic query:** Clean rewritten query (for embeddings)
   - **BM25 query:** Enhanced with synonyms (for keyword search)

5. **Hybrid Retrieval:**
   - Semantic search with clean query
   - BM25 search with enhanced query
   - Combined with 60/40 weighting

6. **Reranking:**
   - Reranker model or keyword boost
   - Refines to most relevant chunks

### Key Configuration

**File:** `wuchat_rag/config.py`

```python
USE_QUERY_REWRITING: bool = True      # Expand abbreviations intelligently
USE_QUERY_EXPANSION: bool = True      # Add synonyms for BM25 only
USE_HYBRID_SEARCH: bool = True        # Combine semantic + BM25
USE_RERANKING: bool = True            # Improve precision with reranker
MAX_RETRIEVED_CHUNKS: int = 20        # Base retrieval count
```

---

## Best Practices Summary

### ✅ DO:

1. **Use clean queries for semantic search**
   - Let embeddings understand synonyms naturally
   - Keep queries semantically meaningful

2. **Use enhanced queries for BM25**
   - Add synonyms for keyword matching
   - Replace terms intelligently (not append)

3. **Expand abbreviations**
   - "MS" → "Master of Science"
   - "MSBA" → "Master of Science in Business Analytics"

4. **Use hybrid search**
   - Combine semantic understanding with keyword matching
   - 60% semantic + 40% BM25 is a good balance

5. **Always use reranking**
   - Improves precision significantly
   - Reranker model > keyword boost

6. **Keep list queries general**
   - "what are some business programs" → "business programs"
   - Don't enumerate specific programs in query

### ❌ DON'T:

1. **Don't append synonyms to semantic queries**
   - "programs program programs degree degrees" is confusing
   - Embeddings understand synonyms already

2. **Don't over-expand queries**
   - Too many synonyms can dilute focus
   - Keep it concise and relevant

3. **Don't skip reranking**
   - Initial retrieval is broad
   - Reranking is essential for accuracy

4. **Don't use multiple redundant strategies**
   - One good strategy is better than three mediocre ones
   - Focus on quality over quantity

---

## Performance Optimization

### For Better Accuracy:

1. **Enable all features:**
   - Query rewriting: `USE_QUERY_REWRITING=True`
   - Query expansion: `USE_QUERY_EXPANSION=True` (for BM25)
   - Hybrid search: `USE_HYBRID_SEARCH=True`
   - Reranking: `USE_RERANKING=True`

2. **Tune retrieval count:**
   - List queries: `MAX_RETRIEVED_CHUNKS * 3` (60 chunks)
   - Normal queries: `MAX_RETRIEVED_CHUNKS * 2` (40 chunks)
   - Reranking will filter to best results

3. **Use reranker model:**
   - BGE reranker is more accurate than keyword boost
   - Pre-loads on startup for faster responses

### For Better Speed:

1. **Disable query rewriting** (if speed is critical)
   - `USE_QUERY_REWRITING=False`
   - Abbreviation expansion still works in query enhancement

2. **Reduce retrieval count:**
   - Lower `MAX_RETRIEVED_CHUNKS` (default: 20)
   - Trade-off: May miss some relevant chunks

3. **Disable reranking** (not recommended)
   - `USE_RERANKING=False`
   - Trade-off: Lower precision

---

## Example: Query Processing

**User Query:** "what are the programs offered in ARTs by WSU?"

**Step 1: Abbreviation Expansion**
```
"what are the programs offered in arts by WSU?"
```

**Step 2: Query Rewriting (LLM)**
```
"arts programs WSU" or "arts degree programs"
```

**Step 3: Query Separation**
- **Semantic query:** "arts programs WSU" (clean, for embeddings)
- **BM25 query:** "arts programs degrees WSU" (with synonyms, for keyword search)

**Step 4: Hybrid Retrieval**
- Semantic search finds chunks about arts programs (semantic similarity)
- BM25 search finds chunks with keywords "arts", "programs", "degrees" (keyword match)
- Combined score: 60% semantic + 40% BM25

**Step 5: Reranking**
- Reranker model scores chunks for relevance
- Top chunks selected for final answer

---

## Troubleshooting

### Low Accuracy Issues:

1. **Check query rewriting:**
   - Is it expanding abbreviations correctly?
   - Is it keeping queries general for list questions?

2. **Check synonym expansion:**
   - Is it only used for BM25 (not semantic)?
   - Are synonyms replacing terms (not appending)?

3. **Check reranking:**
   - Is reranker model loaded?
   - Are reranking scores reasonable?

4. **Check retrieval count:**
   - Are we retrieving enough chunks?
   - List queries need more chunks (60 vs 40)

---

*See also: [Index and Chunk Strategy](03_INDEX_AND_CHUNK_STRATEGY.md), [Refresh Mechanism](05_REFRESH_MECHANISM.md)*

