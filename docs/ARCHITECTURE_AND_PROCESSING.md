# WuChat RAG: Architecture and Document Processing Guide

This document provides a comprehensive explanation of how documents are fetched, processed, indexed, and refreshed in the WuChat RAG system.

---

## Table of Contents

1. [Document Fetching](#1-document-fetching)
2. [Document Processing](#2-document-processing)
3. [Index and Chunk Strategy](#3-index-and-chunk-strategy)
4. [Chunk Storage](#4-chunk-storage)
5. [Refresh Mechanism](#5-refresh-mechanism)
6. [Python Libraries and Dependencies](#6-python-libraries-and-dependencies)
7. [Code File Reference](#7-code-file-reference)

---

## 1. Document Fetching

### 1.1 How Documents are Fetched

Documents are fetched from a configured folder on the filesystem. The system recursively scans the documents folder for supported file types.

**Location:**
- Default: `~/Documents/wuchat_docs` (user's home directory)
- Configurable via: `WUCHAT_DOCS_ROOT` environment variable
- In Docker: `/app/data` (mounted from host)

**Implementation:**
- **File:** `wuchat_rag/api.py`
- **Function:** `_get_document_files_info()`
- **Lines:** 36-64

```python
def _get_document_files_info(docs_folder: Optional[Path] = None) -> Tuple[int, set, Dict[str, float]]:
    """Get information about document files in the folder."""
    # Recursively finds all .md and .pdf files
    md_files = set(docs_folder.rglob("*.md"))
    pdf_files = set(docs_folder.rglob("*.pdf"))
    all_files = md_files | pdf_files
    # Also tracks modification times (mtime) for change detection
```

### 1.2 Supported Document Types

The system currently supports two file types:

1. **Markdown Files (`.md`)**
   - Recursively scanned from the docs folder
   - Supports nested folder structures
   - Source URL extraction from `**Source:** https://...` format

2. **PDF Files (`.pdf`)**
   - Recursively scanned from the docs folder
   - Text extraction from all pages
   - No source URL extraction (PDFs don't have embedded URLs)

**File Type Detection:**
- **File:** `wuchat_rag/api.py`
- **Function:** `refresh_index()` (line 361-377)
- Uses `file_path_obj.suffix.lower()` to determine file type

### 1.3 Document Discovery Process

1. **Initial Scan:**
   - `_get_document_files_info()` scans the docs folder
   - Returns: file count, set of file paths, modification times
   - Used for change detection

2. **Change Detection:**
   - Compares current file count vs. last indexed count
   - Compares file paths (new/removed files)
   - Compares modification times (updated files)
   - **File:** `wuchat_rag/api.py`
   - **Function:** `_check_documents_changed()` (lines 67-103)

3. **File Processing:**
   - Only processes new, updated, or deleted files (incremental)
   - Skips unchanged files for efficiency

---

## 2. Document Processing

### 2.1 Document Loading

Documents are loaded file-by-file with type-specific processing:

#### Markdown Processing

**File:** `wuchat_rag/ingest.py`
**Function:** `load_markdown()` (lines 153-234)

**Process:**
1. Reads markdown file content
2. Extracts Source URL (if present): `**Source:** https://...`
3. Cleans markdown text using `clean_markdown_text()`:
   - Preserves markdown formatting (headings, bold, italic)
   - Removes markdown links: `[text](url)` → `text`
   - Removes images: `![alt](url)` → `alt`
   - Removes horizontal rules
   - Preserves list structure
   - Merges multi-line list items

**What is "Regex-Based Processing"?**

Regex (Regular Expressions) are pattern-matching strings that find and manipulate text based on specific patterns. The markdown processing uses regex for:
- **Selective processing:** Only processes specific markdown elements that need modification
- **Lightweight approach:** Avoids full markdown parsers which are heavier and might over-process
- **Preserves structure:** Keeps markdown syntax intact while cleaning unwanted elements

**How Regex is Used:**

1. **Pattern Matching:** Uses regex patterns to find specific markdown syntax
   - Example: `r'\[([^\]]+)\]\([^\)]+\)'` finds markdown links `[text](url)`
   - Example: `r'\*\*Source:\*\*\s*(https?://[^\s\)]+)'` finds Source URLs

2. **Text Replacement:** Uses `re.sub()` to replace matched patterns
   - Example: `re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)` removes link URLs but keeps the text

3. **Why Regex for Markdown?**
   - **Preserves structure:** Keeps markdown syntax (headings, bold, lists) intact
   - **Selective cleaning:** Only removes what's needed (links, images, horizontal rules)
   - **Lightweight:** No need for full markdown parser libraries
   - **LLM-friendly:** Maintains markdown formatting that LLMs understand well

**Specific Regex Patterns Used:**

- **Links:** `r'\[([^\]]+)\]\([^\)]+\)'` → Converts `[text](url)` to `text`
- **Images:** `r'!\[([^\]]*)\]\([^\)]+\)'` → Converts `![alt](url)` to `alt`
- **Source URL:** `r'\*\*Source:\*\*\s*(https?://[^\s\)]+)'` → Extracts source URL
- **Horizontal rules:** `r'^---+$'` → Removes `---` lines
- **Multi-line lists:** `r'([A-Za-z][A-Za-z ]+?):\n\s*([—–-]\s+[^\n]+)'` → Merges program listings
- **URLs:** `r'https?://[^\s\)]+'` → Removes all URLs (except Source URL)

**Key Function:**
- `clean_markdown_text()` (lines 37-150)
- Uses regex-based processing (no HTML conversion)
- Optimized for LLM understanding

#### PDF Processing

**File:** `wuchat_rag/ingest.py`
**Function:** `load_pdf()` (lines 483-533)

**Process:**
1. Uses `pypdf.PdfReader` to read PDF
2. Extracts text from each page sequentially
3. Combines all pages with `\n\n` separator
4. Cleans text:
   - Removes excessive whitespace
   - Restores paragraph breaks
5. Returns text and `None` for source_url (PDFs don't have source URLs)

**Dependencies:**
- `pypdf` library (optional - PDF support disabled if not installed)

### 2.2 Chunking Strategy

Documents are split into smaller chunks for efficient embedding and retrieval.

#### Markdown Chunking

**File:** `wuchat_rag/ingest.py`
**Function:** `chunk_text_markdown()` (lines 434-480)

**Strategy:**
- **Effective chunk size:** 2x base chunk size (e.g., 1000 chars for base 500)
- **Overlap:** 1/5 of effective chunk size (e.g., 200 chars)
- **Boundary detection priority:**
  1. List item boundaries (preserves program listings)
  2. Paragraph boundaries (double newline)
  3. Sentence boundaries (periods)
  4. Other sentence endings (colons, question marks)

**Key Features:**
- Preserves program listings: "Program Name — Degree Type" stays together
- Handles multi-line entries: "Business Analytics:\n— Master of Science" kept as one unit
- Adds Source URL to each chunk if available
- Respects `MAX_CHUNK_SIZE` limit (2000 chars)

**Configuration:**
- `CHUNK_SIZE`: 500 characters (default, configurable via `WUCHAT_CHUNK_SIZE`)
- `CHUNK_OVERLAP`: 50 characters (default, 10% of chunk size, configurable via `WUCHAT_CHUNK_OVERLAP`)
- **File:** `wuchat_rag/config.py` (lines 39-40)

#### PDF Chunking

**File:** `wuchat_rag/ingest.py`
**Function:** `chunk_text_pdf()` (lines 536-580)

**Strategy:**
- **Chunk size:** Base chunk size (500 chars, no 2x multiplier)
- **Overlap:** Standard overlap (50 chars)
- **Boundary detection:** Sentence and paragraph boundaries
- Simpler than markdown (no list item preservation)

**Why different?**
- PDFs don't have the same structure as markdown
- No program listings to preserve
- Standard chunking is sufficient

### 2.3 Chunk Data Structure

**File:** `wuchat_rag/ingest.py`
**Class:** `DocumentChunk` (lines 26-34)

```python
@dataclass
class DocumentChunk:
    text: str                    # The chunk text content
    source_file: str            # Sanitized source file name
    chunk_index: int            # Index within the document
    page_number: Optional[int]  # Page number (for PDFs)
    start_char: Optional[int]   # Character start position
    end_char: Optional[int]     # Character end position
```

---

## 3. Index and Chunk Strategy

### 3.1 Embedding Generation

**File:** `wuchat_rag/vectorstore.py`
**Class:** `EmbeddingModel` (lines 38-127)

**Process:**
1. Loads sentence-transformers model from Hugging Face
2. Generates embeddings for each chunk text
3. Uses batching for memory efficiency

**Function:** `embed()` (lines 92-127)
- Processes texts in batches (default: 32)
- Returns list of embedding vectors (384 dimensions for all-MiniLM-L6-v2)

**Model:**
- Default: `sentence-transformers/all-MiniLM-L6-v2`
- Dimension: 384
- Device: CPU or CUDA (configurable)
- **Configuration:** `wuchat_rag/config.py` (lines 29-30)

**Dependencies:**
- `sentence-transformers` library
- `torch` (PyTorch) for model execution

### 3.2 Vector Store

**File:** `wuchat_rag/vectorstore.py`
**Class:** `ChromaVectorStore` (lines 129-457)

**Storage:**
- Uses ChromaDB for persistent vector storage
- Collection name: `wuchat_documents`
- Persistence directory: `./chroma_db` (configurable)

**Key Methods:**
- `add_chunks()`: Adds chunks with embeddings to the store
- `search()`: Semantic search using cosine similarity
- `count()`: Returns total number of chunks
- `clear()`: Clears all chunks (for rebuild)

**Dependencies:**
- `chromadb` library

### 3.3 Index Building

**File:** `wuchat_rag/vectorstore.py`
**Function:** `build_index()` (lines 459-550)

**Process:**
1. Initializes ChromaDB collection
2. Loads documents from folder (if index is empty or force rebuild)
3. Generates embeddings in batches
4. Stores chunks with metadata in ChromaDB

**Incremental Building:**
- Checks if index already exists (`vector_store.count()`)
- Skips document loading if index exists and `force_rebuild=False`
- Only processes new/changed files during refresh

**Batching:**
- Embeddings generated in batches (default: 32)
- Chunks added in batches to avoid memory issues
- **File:** `wuchat_rag/api.py` (lines 388-402)

---

## 4. Chunk Storage

### 4.1 Storage Format

Chunks are stored in ChromaDB with the following structure:

**ID Format:**
- `{source_file}_{chunk_index}`
- Example: `academics_Degree-Programs.md_0`

**Metadata:**
```python
{
    "source_file": "academics_Degree-Programs.md",
    "chunk_index": 0,
    "page_number": None,  # For PDFs, this would be the page number
}
```

**Document:**
- The chunk text content

**Embedding:**
- 384-dimensional vector (for all-MiniLM-L6-v2 model)

### 4.2 Storage Location

**File:** `wuchat_rag/config.py`
**Configuration:** `CHROMA_PERSIST_DIR` (line 44)

- Default: `./chroma_db` (relative to application root)
- Configurable via: `WUCHAT_CHROMA_PERSIST_DIR` environment variable
- In Docker: `/app/chroma_db` (persisted via volume)

**Persistence:**
- ChromaDB stores data on disk
- Survives container restarts
- Can be backed up by copying the `chroma_db` directory

### 4.3 Storage Operations

**File:** `wuchat_rag/vectorstore.py`
**Class:** `ChromaVectorStore`

**Adding Chunks:**
```python
def add_chunks(self, chunks: List[DocumentChunk], embeddings: List[List[float]]):
    # Creates IDs, metadata, and documents lists
    # Calls collection.add() to store in ChromaDB
```

**Retrieving Chunks:**
```python
def search(self, query_embedding: List[float], top_k: int = 20):
    # Uses collection.query() with cosine similarity
    # Returns chunks sorted by relevance score
```

**Deleting Chunks:**
```python
# Used during refresh for deleted files
vs.collection.delete(ids=[chunk_ids])
```

---

## 5. Refresh Mechanism

### 5.1 Automatic Refresh

**File:** `api_server.py`
**Function:** `auto_refresh_background_task()` (lines 50-111)

**How it works:**
1. Background task runs continuously
2. Checks for document changes every 30 seconds (configurable)
3. Calls `refresh_index()` if changes detected
4. Runs in async event loop (non-blocking)

**Configuration:**
- **File:** `wuchat_rag/config.py`
- `AUTO_REFRESH_ENABLED`: `True` (default)
- `AUTO_REFRESH_INTERVAL_SECONDS`: `30` (default)
- **Environment variables:**
  - `WUCHAT_AUTO_REFRESH_ENABLED`
  - `WUCHAT_AUTO_REFRESH_INTERVAL`

**Startup:**
- **File:** `api_server.py` (lines 193-197)
- Task created during FastAPI startup event
- Logs: "Auto-refresh background task started"

### 5.2 Manual Refresh

**File:** `api_server.py`
**Endpoint:** `POST /api/refresh` (lines 463-481)

**Process:**
1. Calls `refresh_index()` in background thread pool
2. Returns immediately with "processing" status
3. Actual refresh runs asynchronously
4. Check logs for progress

**File:** `wuchat_rag/api.py`
**Function:** `refresh_index()` (lines 220-434)

### 5.3 Incremental Refresh Process

**File:** `wuchat_rag/api.py`
**Function:** `refresh_index()` (lines 220-434)

**Steps:**

1. **Change Detection:**
   - Compares file count, paths, and modification times
   - **Function:** `_check_documents_changed()` (lines 67-103)

2. **Identify Changes:**
   - New files: files not in existing index
   - Deleted files: source_files in index but not in filesystem
   - Updated files: files with different modification times

3. **Process Deletions:**
   - Finds all chunks for deleted source_files
   - Deletes chunks from ChromaDB
   - **Lines:** 304-316

4. **Process Updates:**
   - Removes old chunks for updated files
   - Treats updated files as new (re-indexes)
   - **Lines:** 318-335

5. **Process New Files:**
   - Loads and chunks each new file
   - Generates embeddings in batches
   - Adds chunks to ChromaDB incrementally
   - **Lines:** 337-408

6. **Update Tracking:**
   - Updates file count, paths, and modification times
   - **Function:** `_update_indexed_files_info()` (lines 106-117)

### 5.4 Change Detection Details

**File:** `wuchat_rag/api.py`
**Function:** `_check_documents_changed()` (lines 67-103)

**Checks:**
1. **File count change:** `current_count != _last_indexed_file_count`
2. **File path change:** `current_paths != _last_indexed_file_hashes`
3. **Modification time change:** `current_mtime != _last_indexed_file_mtimes[file_path]`

**Tracking Variables:**
- `_last_indexed_file_count`: Number of files last indexed
- `_last_indexed_file_hashes`: Set of file paths last indexed
- `_last_indexed_file_mtimes`: Dictionary of file_path → modification time

### 5.5 Batch Processing

**File:** `wuchat_rag/api.py`
**Function:** `refresh_index()` (lines 388-402)

**Batching Strategy:**
- **Chunk batch size:** 50 chunks per batch
- **Embedding batch size:** 16 texts per batch
- Processes files one-by-one to avoid memory issues
- Logs progress every 10 batches

**Why batching?**
- Prevents memory overflow with large documents
- Allows processing of 344k+ chunks efficiently
- Provides progress visibility

---

## 6. Python Libraries and Dependencies

### 6.1 Core Dependencies

**File:** `requirements.txt`

#### Vector Store
- **`chromadb>=0.4.0`**
  - Purpose: Vector database for storing embeddings
  - Usage: `wuchat_rag/vectorstore.py`
  - Provides: Persistent vector storage, similarity search

#### Embeddings
- **`sentence-transformers>=2.2.0`**
  - Purpose: Generate text embeddings
  - Usage: `wuchat_rag/vectorstore.py` (EmbeddingModel class)
  - Models: Hugging Face sentence-transformers models
  - Default: `all-MiniLM-L6-v2` (384 dimensions)

- **`torch>=2.0.0`**
  - Purpose: PyTorch backend for sentence-transformers
  - Required by: sentence-transformers

#### Document Processing
- **`pypdf>=3.0.0`**
  - Purpose: PDF text extraction
  - Usage: `wuchat_rag/ingest.py` (load_pdf function)
  - Optional: PDF support disabled if not installed

#### Retrieval
- **`rank-bm25>=0.2.2`**
  - Purpose: BM25 keyword search for hybrid retrieval
  - Usage: `wuchat_rag/vectorstore.py` (hybrid search)
  - Provides: Keyword-based retrieval complementing semantic search

#### Reranking
- **`transformers>=4.30.0`**
  - Purpose: Load and run reranker models
  - Usage: `wuchat_rag/reranker_model.py`
  - Model: `BAAI/bge-reranker-v2-m3`

- **`accelerate>=0.20.0`**
  - Purpose: Efficient model loading and execution
  - Required by: transformers for large models

#### API Server
- **`fastapi>=0.104.0`**
  - Purpose: REST API framework
  - Usage: `api_server.py`
  - Provides: HTTP endpoints, request/response handling

- **`uvicorn[standard]>=0.24.0`**
  - Purpose: ASGI server for FastAPI
  - Usage: Runs `api_server.py`
  - Provides: HTTP server, async support

- **`pydantic>=2.0.0`**
  - Purpose: Data validation
  - Required by: FastAPI

#### HTTP Client
- **`requests>=2.31.0`**
  - Purpose: HTTP requests to LLM APIs
  - Usage: `wuchat_rag/llm_client.py`
  - Provides: Connection pooling, retry logic

#### Utilities
- **`python-dotenv>=1.0.0`**
  - Purpose: Load environment variables from .env file
  - Usage: `wuchat_rag/config.py`
  - Optional: Gracefully handles missing .env file

- **`typing-extensions>=4.5.0`**
  - Purpose: Enhanced type hints
  - Usage: Throughout codebase for type annotations

#### UI (Optional)
- **`streamlit>=1.28.0`**
  - Purpose: Web UI for testing
  - Usage: `app_streamlit.py`
  - Optional: Only needed for Streamlit interface

### 6.2 Standard Library Modules

**File:** `wuchat_rag/ingest.py`
- `re`: Regex for markdown cleaning
- `pathlib.Path`: File path handling
- `logging`: Logging functionality

**File:** `wuchat_rag/api.py`
- `pathlib.Path`: File path operations
- `typing`: Type hints (Dict, List, Optional, Tuple)
- `os`: Environment variable access
- `logging`: Logging

**File:** `api_server.py`
- `asyncio`: Async event loop for background tasks
- `concurrent.futures.ThreadPoolExecutor`: Background thread execution
- `logging`: Logging configuration

---

## 7. Code File Reference

### 7.1 Document Processing Files

#### `wuchat_rag/ingest.py`
**Purpose:** Document loading and chunking

**Key Functions:**
- `load_documents_from_folder()` (lines 555-569): Main entry point
- `load_markdown()` (lines 153-234): Load and clean markdown files
- `load_pdf()` (lines 483-533): Extract text from PDF files
- `clean_markdown_text()` (lines 37-150): Clean markdown for LLM
- `chunk_text_markdown()` (lines 434-480): Chunk markdown with smart boundaries
- `chunk_text_pdf()` (lines 536-580): Chunk PDF text

**Classes:**
- `DocumentChunk` (lines 26-34): Data structure for chunks

**Dependencies:**
- `pypdf` (optional): PDF support
- `re`: Regex processing
- `pathlib.Path`: File operations

#### `wuchat_rag/api.py`
**Purpose:** High-level API for document indexing and refresh

**Key Functions:**
- `refresh_index()` (lines 220-434): Incremental index refresh
- `initialize_index()` (lines 180-217): Build index from scratch
- `_check_documents_changed()` (lines 67-103): Detect file changes
- `_get_document_files_info()` (lines 36-64): Scan docs folder
- `_update_indexed_files_info()` (lines 106-117): Update tracking info

**Global Variables:**
- `_last_indexed_file_count`: Track file count
- `_last_indexed_file_hashes`: Track file paths
- `_last_indexed_file_mtimes`: Track modification times

**Dependencies:**
- `wuchat_rag.ingest`: Document loading
- `wuchat_rag.vectorstore`: Index building
- `wuchat_rag.config`: Configuration

### 7.2 Index and Storage Files

#### `wuchat_rag/vectorstore.py`
**Purpose:** Vector store implementation and embedding generation

**Classes:**
- `EmbeddingModel` (lines 38-127): Wrapper for sentence-transformers
- `ChromaVectorStore` (lines 129-457): ChromaDB vector store

**Key Functions:**
- `build_index()` (lines 459-550): Build or rebuild index
- `EmbeddingModel.embed()` (lines 92-127): Generate embeddings with batching
- `ChromaVectorStore.add_chunks()` (lines 200-250): Add chunks to store
- `ChromaVectorStore.search()` (lines 252-320): Semantic search
- `ChromaVectorStore.count()` (lines 429-431): Get chunk count

**Dependencies:**
- `chromadb`: Vector database
- `sentence_transformers`: Embedding generation
- `rank_bm25`: BM25 keyword search

#### `wuchat_rag/config.py`
**Purpose:** Configuration management

**Class:**
- `Settings` (lines 22-180): Application settings with environment variable overrides

**Key Settings:**
- `DOCS_ROOT`: Documents folder path
- `CHUNK_SIZE`: Chunk size (default: 500, configurable via `WUCHAT_CHUNK_SIZE` environment variable)
- `CHUNK_OVERLAP`: Overlap size (default: 75)
- `EMBEDDING_MODEL_NAME`: Embedding model (default: all-MiniLM-L6-v2)
- `CHROMA_PERSIST_DIR`: ChromaDB storage location
- `AUTO_REFRESH_ENABLED`: Enable auto-refresh (default: True)
- `AUTO_REFRESH_INTERVAL_SECONDS`: Refresh interval (default: 30)

**Dependencies:**
- `python-dotenv`: .env file loading (optional)

### 7.3 Refresh Mechanism Files

#### `api_server.py`
**Purpose:** FastAPI server with auto-refresh background task

**Key Functions:**
- `auto_refresh_background_task()` (lines 50-111): Background refresh loop
- `startup_event()` (lines 126-191): FastAPI startup, starts auto-refresh
- `refresh_endpoint()` (lines 463-481): Manual refresh endpoint

**Endpoints:**
- `POST /api/refresh`: Manual refresh trigger
- `POST /api/rebuild`: Rebuild index from scratch
- `GET /api/status`: Get index status

**Dependencies:**
- `fastapi`: API framework
- `uvicorn`: ASGI server
- `asyncio`: Async event loop
- `concurrent.futures`: Thread pool for background tasks

### 7.4 Supporting Files

#### `wuchat_rag/security.py`
**Purpose:** Security utilities

**Key Functions:**
- `safe_filename()`: Sanitize file names for storage

#### `wuchat_rag/rag_pipeline.py`
**Purpose:** RAG pipeline for question answering

**Note:** Not directly related to document processing, but uses the indexed chunks for retrieval.

---

## Summary

### Document Flow

1. **Fetch:** `_get_document_files_info()` scans docs folder
2. **Load:** `load_markdown()` or `load_pdf()` extracts text
3. **Chunk:** `chunk_text_markdown()` or `chunk_text_pdf()` splits text
4. **Embed:** `EmbeddingModel.embed()` generates vectors
5. **Store:** `ChromaVectorStore.add_chunks()` saves to ChromaDB
6. **Refresh:** `refresh_index()` detects changes and updates incrementally

### Key Libraries

- **chromadb**: Vector storage
- **sentence-transformers**: Embeddings
- **pypdf**: PDF processing
- **fastapi/uvicorn**: API server
- **transformers**: Reranker models

### Key Files

- **`wuchat_rag/ingest.py`**: Document loading and chunking
- **`wuchat_rag/vectorstore.py`**: Embeddings and vector storage
- **`wuchat_rag/api.py`**: Index management and refresh
- **`api_server.py`**: Auto-refresh background task
- **`wuchat_rag/config.py`**: Configuration

---

*Last updated: December 2024*

