# Vector DB Manipulation Scripts

Scripts for managing the Qdrant vector database outside of the main RAG pipeline.

## Scripts

### 1. `sync_vectordb.py` - Sync with Scraper Hash File

Synchronizes the Qdrant vector database with documents from the scraper pipeline using **content hash-based change detection**.

**What it does:**
- **NEW documents**: Ingest documents that exist in scraper hash file but not in Qdrant
- **UPDATED documents**: Re-ingest documents where content hash has changed
- **REMOVED documents**: Delete chunks for documents no longer in scraper hash file

**Usage:**
```bash
# Preview changes (dry run)
python sync_vectordb.py --dry-run

# Apply changes
python sync_vectordb.py

# Limit to first N documents (for testing)
python sync_vectordb.py --limit 100

# Verbose output
python sync_vectordb.py --verbose
```

**Configuration (from .env):**
- `DOCS_HOST_PATH` - Path to documents folder
- `WUCHAT_SCRAPER_HASH_FILE` - Path to scraper hash JSON file
- `WUCHAT_QDRANT_HOST` - Qdrant host (default: localhost)
- `WUCHAT_QDRANT_PORT` - Qdrant port (default: 6333)
- `WUCHAT_QDRANT_COLLECTION_NAME` - Collection name (default: wuchat_docs)

---

### 2. `delete_by_urls.py` - Delete Chunks by URL List

Deletes document chunks from the vector database for URLs listed in a text file.

**Usage:**
```bash
# Preview deletions (dry run)
python delete_by_urls.py urls_to_delete.txt --dry-run

# Delete chunks
python delete_by_urls.py urls_to_delete.txt

# Verbose output
python delete_by_urls.py urls_to_delete.txt --verbose
```

**Input file format (`urls_to_delete.txt`):**
```text
# Comments start with #
https://wichita.edu/about/history.php
wichita.edu/admissions/apply.php
https://wichita.edu/academics/programs.php
```

---

## Qdrant Metadata Schema

Documents are stored with the following metadata fields:

| Field | Description |
|-------|-------------|
| `text` | Chunk text content |
| `source_file` | Sanitized filename (e.g., `about_history.md`) |
| `source_url` | Original URL (e.g., `https://wichita.edu/about/history.php`) |
| `chunk_index` | Index of chunk within document |
| `content_hash` | SHA256 hash from scraper (for change detection) |
| `file_path` | Relative path from docs root (e.g., `about/history/history.md`) |
| `headings` | Heading hierarchy (comma-separated) |

---

## Workflow

### Initial Ingestion
1. Run scraper to populate documents in `DOCS_HOST_PATH`
2. Scraper generates `url_hashes.json` with content hashes
3. Run `sync_vectordb.py` to ingest all documents

### Incremental Updates
1. Run scraper to update changed documents
2. Scraper updates `url_hashes.json` with new hashes
3. Run `sync_vectordb.py --dry-run` to preview changes
4. Run `sync_vectordb.py` to apply changes

### Manual Cleanup
1. Add URLs to `urls_to_delete.txt`
2. Run `python delete_by_urls.py urls_to_delete.txt --dry-run`
3. Run `python delete_by_urls.py urls_to_delete.txt`
