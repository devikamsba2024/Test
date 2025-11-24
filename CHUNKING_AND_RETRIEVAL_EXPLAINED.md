# Chunking and Retrieval Explained

This document explains how chunks are created from documents and how they are retrieved during queries.

## 1. HOW CHUNKS ARE CREATED

### Step 1: Document Loading

Documents are loaded from the configured folder (`~/Documents/wuchat_docs` by default).

**For Markdown files:**
- Reads the `.md` file
- Extracts the **Source URL** (if present in format `**Source:** https://...`)
- Cleans the markdown using direct regex parsing (no HTML conversion):
  - **Preserves markdown formatting** for better LLM understanding:
  - Removes markdown links: `[text](url)` → `text` (keeps text, removes URL)
  - Removes horizontal rules (decorative, not semantic)
  - Removes markdown images: `![alt](url)` → `alt` (keeps alt text if available)
  - Removes all URLs except the main Source URL
  - Merges multi-line list items (e.g., "Business Analytics:\n— Master of Science" becomes single line)
  - Preserves program listing structure and markdown syntax

### Step 2: Chunking Strategy

#### For Markdown Files (Markdown-Optimized Chunking)

**Function:** `chunk_text_markdown()`

**Function:** `chunk_text_markdown()`

**Strategy:**
- Uses **larger chunks** (2x chunk size = 1500 chars effective for base 750)
- Less overlap between chunks (1/5 of effective chunk size)
- Smart boundary detection with priority:
  1. **List item boundaries** (preserves program listings together)
  2. Paragraph boundaries (double newline)
  3. Sentence boundaries (periods)
  4. Other sentence endings (colons, question marks)

**Key Features:**
- Preserves program listings: "Program Name — Degree Type" stays together
- Handles multi-line entries: "Business Analytics:\n— Master of Science" kept as one unit
- Adds Source URL to each chunk if available
- Respects `MAX_CHUNK_SIZE` limit (2000 chars)

#### For PDF Files (Standard Chunking)

**Function:** `chunk_text_pdf()`

**Strategy:**
- Uses **base chunk size** (750 chars, no 2x multiplier)
- Standard overlap between chunks (1/2 of chunk size)
- Smart boundary detection (same as Markdown):
  1. Paragraph boundaries
  2. Sentence boundaries
  3. Other sentence endings

**Key Features:**
- Extracts text from all pages using `pypdf`
- No Source URL extraction (PDFs don't have this metadata)
- Uses standard chunking since PDFs don't have the same structure as Markdown

### Step 3: Chunk Metadata

Each chunk stores:
- `text`: The actual text content
- `source_file`: Original filename (e.g., "Degree-Programs.md")
- `chunk_index`: Position in the document (0, 1, 2, ...)
- `page_number`: None (not used for Markdown files)
- `source_url`: Main Source URL (extracted from Markdown, added to chunk text)

### Step 4: Embedding Generation

- Each chunk text is converted to an embedding vector using `sentence-transformers/all-MiniLM-L6-v2`
- Embeddings capture semantic meaning of the text
- Stored in ChromaDB vector store

### Example: Degree-Programs.md

```
File size: 28,897 characters
Chunks created: ~85 chunks
Average chunk size: ~434 characters (Markdown uses 2x size = 1500 chars effective for base 750)
Chunks with business programs: ~14 chunks
```

**Why many chunks?**
- Document contains 1000+ program listings
- Programs are spread alphabetically (A-Z)
- Business programs appear in multiple chunks
- Each chunk contains ~10-15 program listings

---

## 2. HOW CHUNKS ARE RETRIEVED

### Step 1: Query Processing

**User Query:** "List some of the business programs offered by WSU"

**Processing Pipeline:**
1. **Query Sanitization** - Removes dangerous characters, validates length
2. **Query Rewriting** (optional) - LLM expands abbreviations:
   - "MS" → "Master of Science"
   - "WSU" → Kept as "WSU" (not expanded to avoid confusion)
3. **Query Enhancement** (optional) - Adds synonyms:
   - "offering" → adds "offers", "has", "provides"
4. **Embedding Generation** - Converts query to embedding vector

### Step 2: Retrieval Strategies

The system uses **multiple retrieval strategies** and combines results:

**List Query Detection:**
- Detects queries asking for lists (keywords: "list", "what are", "show me", "which", "name some", "some of")
- For list queries: Retrieves `MAX_RETRIEVED_CHUNKS * 3` = 60 chunks per strategy (more candidates)
- For normal queries: Retrieves `MAX_RETRIEVED_CHUNKS * 2` = 40 chunks per strategy

#### Strategy 1: Enhanced Query
- Uses the enhanced/expanded query
- Retrieves 40 chunks (normal) or 60 chunks (list queries)

#### Strategy 2: Rewritten Query (if different)
- Uses LLM-rewritten query
- Retrieves another set of chunks (40 or 60 depending on query type)

#### Strategy 3: Original Query (fallback)
- Uses the original sanitized query
- Ensures we don't miss relevant chunks

### Step 3: Hybrid Search (Semantic + BM25)

For each query, the system performs **two types of search**:

#### Semantic Search (Vector Similarity)
- Compares query embedding with chunk embeddings
- Uses cosine similarity to find semantically similar chunks
- Returns top `k * 2` chunks

#### BM25 Keyword Search
- Tokenizes query and chunk texts
- Uses BM25Okapi algorithm for keyword matching
- Finds chunks containing query keywords (e.g., "Business", "Administration", "programs")
- Returns top `k * 2` chunks

#### Score Combination
- **60% semantic score** + **40% BM25 score** = Combined score
- Balanced approach: semantic understanding with strong keyword matching
- BM25 helps with exact keyword matches (important for program names like "Data Science")
- Both scores normalized to 0-1 range before combining

**Example:**
```
Chunk contains "Business Administration"
- Semantic similarity: 0.75
- BM25 score: 0.85 (keyword match)
- Combined: 0.6 * 0.75 + 0.4 * 0.85 = 0.79
```

### Step 4: Reranking and Document Diversity

After combining results from all strategies:

1. **Reciprocal Rank Fusion (RRF)** (if multiple result sets):
   - Combines rankings from different retrieval strategies
   - Prevents over-reliance on single strategy

2. **Semantic Reranking with BGE Reranker Model** (NEW):
   - Uses `BAAI/bge-reranker-v2-m3` for deep semantic understanding
   - Processes query-chunk pairs to score relevance
   - Automatically uses GPU if available, falls back to CPU
   - Reranks top 50 chunks (configurable) for efficiency
   - **Falls back to keyword boost** if model unavailable
   - Provides 10-30% improvement in retrieval accuracy

3. **Document Diversity for List Queries**:
   - For list queries, ensures we get chunks from list-heavy documents
   - Identifies list documents (e.g., `Degree-Programs.md`)
   - Ensures 5-10 chunks from list documents (if available)
   - Fills remaining slots with other chunks
   - Prioritizes list chunks for better coverage

4. **Final Selection**:
   - Selects top `MAX_RETRIEVED_CHUNKS` (default: 20)
   - Sorts by final combined score
   - For list queries: Typically 5-10 chunks from list documents + 10-15 from others

### Step 5: Context Building

- Selected chunks are concatenated with separator: `"\n\n---\n\n"`
- This context is sent to the LLM for answer generation
- LLM extracts program information from the context

---

## 3. CHALLENGES AND LIMITATIONS

### Challenge 1: Business Programs Spread Across Multiple Chunks

**Problem:**
- `Degree-Programs.md` has ~85 chunks
- Business programs appear in ~13 chunks
- Query might only retrieve 1-2 chunks
- Missing programs not in retrieved chunks

**Current Solution:**
- Hybrid search (BM25) helps match specific program names
- Multiple retrieval strategies increase recall
- For list queries: Retrieves up to 60 chunks per strategy (180 total before deduplication)
- Document diversity ensures 5-10 chunks from `Degree-Programs.md` for list queries
- Final selection: 20 chunks (5-10 from list documents + 10-15 from others)

### Challenge 2: Generic Queries Don't Match Specific Program Names

**Problem:**
- Query: "business programs"
- Doesn't contain specific names like "Business Administration", "Business Analytics"
- Semantic search might miss relevant chunks

**Current Solution:**
- BM25 keyword matching helps (matches "Business" keyword)
- Query rewriting could expand "business programs" → "Business Administration Business Analytics"
- Hybrid search combines semantic + keyword matching

### Challenge 3: Limited Context Window

**Problem:**
- Can only send top 20 chunks to LLM
- Business programs might be in chunks ranked 21-40

**Potential Solutions:**
1. Increase `MAX_RETRIEVED_CHUNKS` (trade-off: slower, more cost)
2. Improve retrieval to rank business program chunks higher
3. Document-aware retrieval (prioritize `Degree-Programs.md` for program queries)

---

## 4. CONFIGURATION PARAMETERS

### Chunking
- `CHUNK_SIZE`: 750 (base), 1500 (Markdown effective = 2x base, capped at MAX_CHUNK_SIZE)
- `CHUNK_OVERLAP`: 75 (base), ~150 (Markdown effective = 1/5 of effective chunk size)
- `MAX_CHUNK_SIZE`: 2000 (safety limit)

### Retrieval
- `MAX_RETRIEVED_CHUNKS`: 20 (final chunks sent to LLM)
- `RETRIEVAL_SCORE_THRESHOLD`: 0.0 (include all chunks, reranking filters)
- `USE_HYBRID_SEARCH`: True (semantic + BM25)
- `USE_RERANKING`: True (RRF + reranker model or keyword boost)
- `USE_QUERY_REWRITING`: True (LLM expansion)
- **List Query Detection**: Automatically detects and adjusts retrieval for list queries
- **Document Diversity**: Ensures 5-10 chunks from list documents for list queries

### Reranker Model
- `RERANKER_MODEL_NAME`: "BAAI/bge-reranker-v2-m3" (state-of-the-art reranker)
- `RERANKER_DEVICE`: "auto" (auto-detects GPU, falls back to CPU)
- `USE_RERANKER_MODEL`: True (use dedicated reranker, falls back to keyword boost if unavailable)
- `RERANKER_TOP_K`: 50 (number of chunks to rerank with model)

### Hybrid Search Weights
- Semantic: 40%
- BM25: 60%

---

## 5. VISUAL EXAMPLE

### Chunking Process
```
Degree-Programs.md (28,897 chars)
    ↓
    [Clean Markdown: Direct regex parsing, Preserve Source URL]
    ↓
    [Chunk into ~85 chunks (1500 chars effective)]
    ↓
Chunk 0: "Accountancy — Master of Accountancy\nAccounting — BBA..."
Chunk 5: "Business Administration — BBA\nBusiness Administration — MBA..."
Chunk 6: "Business Analytics — Minor\nBusiness Analytics — MS..."
Chunk 12: "Finance — BBA\nFinance — Minor..."
    ...
    ↓
    [Generate Embeddings]
    ↓
[Store in ChromaDB with metadata]
```

### Retrieval Process
```
Query: "List some of the business programs offered by WSU"
    ↓
[Detect List Query] → Recognizes "list" keyword
    ↓
[Query Rewriting] → "business programs Master of Business Administration"
    ↓
[Generate Query Embedding]
    ↓
[Retrieve 60 chunks per strategy] (instead of 40 for list queries)
    ↓
[Semantic Search] → Finds chunks semantically similar
[BM25 Search] → Finds chunks with keywords "business", "programs", "administration"
    ↓
[Combine Scores] → Weighted average (60% semantic, 40% BM25)
    ↓
[RRF Reranking] → Combines results from all strategies
    ↓
[BGE Reranker Model] → Semantic reranking of top 50 chunks (GPU if available)
    ↓
[Document Diversity] → Ensures 5-10 chunks from Degree-Programs.md
    ↓
[Final Selection] → Top 20 chunks (5-10 from Degree-Programs.md + 10-15 from others)
    ↓
[Send to LLM] → LLM extracts programs from context
    ↓
Answer: "Business Administration (BBA, MBA), Business Analytics (MS, Minor), Accounting (BBA, Minor), Finance (BBA, Minor), ..."
```

---

## 6. CURRENT IMPLEMENTATION STATUS

### Implemented Solutions:

1. **Document Diversity for List Queries:**
   - ✅ Automatically detects list queries (keywords: "list", "what are", "show me", etc.)
   - ✅ Retrieves 60 chunks per strategy for list queries (vs 40 for normal queries)
   - ✅ Ensures 5-10 chunks from list documents (e.g., `Degree-Programs.md`)
   - ✅ Prioritizes list chunks in final selection

2. **Hybrid Search:**
   - ✅ Semantic search (40% weight) + BM25 keyword search (60% weight)
   - ✅ BM25 weighted higher for exact keyword matches

3. **Multiple Retrieval Strategies:**
   - ✅ Enhanced query, rewritten query, original query
   - ✅ RRF reranking to combine results
   - ✅ BGE reranker model for semantic reranking (GPU when available)

4. **Optimized Chunking:**
   - ✅ Larger chunks for Markdown (1500 chars effective)
   - ✅ Smart boundary detection preserves program listings
   - ✅ Direct regex parsing (no HTML conversion overhead)

### Result:

For queries like "List some of the business programs offered by WSU":
- Retrieves 5-10 chunks from `Degree-Programs.md`
- Provides representative sample of business programs
- Includes Source URL in answer
- Works for any list query pattern

---

This is the current implementation. The system uses hybrid search (semantic + BM25) with multiple retrieval strategies, reranking, and document diversity to find relevant chunks.

