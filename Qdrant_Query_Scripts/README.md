# Qdrant Query Scripts

A collection of utility scripts for querying and analyzing the Qdrant vector database used in the WuChat RAG pipeline.

## Prerequisites

- Python 3.8+
- Qdrant server running (default: localhost:6333)
- Dependencies from `../requirements.txt`
- Environment variables configured in `../.env`

## Scripts Overview

### 1. Documents Without Hashes
**File:** `1_documents_without_hashes.py`

Identifies documents (by unique source_file) that have chunks in Qdrant but are missing the `content_hash` metadata field.

```bash
python 1_documents_without_hashes.py [--verbose]
```

**Use case:** Find documents that were ingested before hash tracking was implemented, or identify data integrity issues.

---

### 2. List Unique Source URLs
**File:** `2_list_unique_source_urls.py`

Extracts and lists all unique source URLs from the vector database. Optionally saves to a file.

```bash
# Display all unique URLs
python 2_list_unique_source_urls.py

# Save to file
python 2_list_unique_source_urls.py --output urls.txt

# Verbose mode
python 2_list_unique_source_urls.py --verbose
```

**Use case:** Get a complete inventory of all indexed URLs, export for review, or create deletion lists.

---

### 3. Chunks Per URL
**File:** `3_chunks_per_url.py`

Shows how many chunks a given URL (or all URLs) are split into in the vector database.

```bash
# Count chunks for a specific URL
python 3_chunks_per_url.py --url "https://wichita.edu/about/history.php"

# Count chunks for all URLs (sorted by chunk count)
python 3_chunks_per_url.py --all

# Show top 20 URLs by chunk count
python 3_chunks_per_url.py --all --top 20
```

**Use case:** Identify large documents, analyze chunking patterns, or find outliers.

---

### 4. Last Ingestion Time
**File:** `4_last_ingestion_time.py`

Checks when chunks were last ingested by examining ingestion timestamps (if available in metadata) and content hashes.

```bash
# Check overall ingestion metadata
python 4_last_ingestion_time.py

# Check specific URL
python 4_last_ingestion_time.py --url "https://wichita.edu/about/history.php"
```

**Note:** Qdrant doesn't automatically track ingestion time. This script checks for custom `ingestion_time` metadata fields and analyzes content hashes to identify potentially stale documents.

**Use case:** Verify freshness of documents, identify which documents need re-ingestion.

---

### 5. Collection Statistics
**File:** `5_collection_stats.py`

Provides comprehensive statistics about the Qdrant collection including:
- Total documents and chunks
- Vector dimensions and configuration
- Top sources by chunk count
- Metadata field coverage analysis
- Storage size estimates

```bash
python 5_collection_stats.py [--verbose]
```

**Use case:** Get a complete overview of your vector database health and composition.

---

### 6. Search by Metadata
**File:** `6_search_by_metadata.py`

Search for chunks using metadata filters (source_file, source_url patterns, content_hash).

```bash
# Find all chunks from a specific file
python 6_search_by_metadata.py --source-file "about_history.md"

# Find all chunks containing a URL pattern
python 6_search_by_metadata.py --url-contains "admissions"

# Find chunks with specific content hash
python 6_search_by_metadata.py --hash "abc123..."

# Limit results
python 6_search_by_metadata.py --source-file "about_history.md" --limit 10
```

**Use case:** Debug specific documents, verify ingestion, or inspect chunk content.

---

### 7. Compare with Hash File
**File:** `7_compare_with_hash_file.py`

Compares URLs and content hashes in Qdrant with the scraper's hash file to identify:
- URLs in hash file but not in Qdrant (should be ingested)
- URLs in Qdrant but not in hash file (orphaned, should be deleted)
- URLs with mismatched hashes (should be re-ingested)

```bash
# Use hash file from environment variable
python 7_compare_with_hash_file.py

# Specify hash file explicitly
python 7_compare_with_hash_file.py --hash-file /path/to/url_hashes.json
```

**Use case:** Verify sync status, identify drift between scraper and vector DB.

---

## Environment Configuration

These scripts read configuration from environment variables (typically set in `../.env`):

```bash
# Qdrant connection
WUCHAT_QDRANT_HOST=localhost         # or "qdrant" for Docker
WUCHAT_QDRANT_PORT=6333
WUCHAT_QDRANT_COLLECTION_NAME=wuchat_docs

# Scraper hash file (for script 7)
WUCHAT_SCRAPER_HASH_FILE=/path/to/url_hashes.json
```

## Common Workflows

### Check Database Health
```bash
# Get overall stats
python 5_collection_stats.py

# Check for documents without hashes
python 1_documents_without_hashes.py

# Verify sync with scraper
python 7_compare_with_hash_file.py
```

### Analyze Specific Document
```bash
# How many chunks?
python 3_chunks_per_url.py --url "https://example.com/page"

# View the chunks
python 6_search_by_metadata.py --source-url "https://example.com/page"

# Check freshness
python 4_last_ingestion_time.py --url "https://example.com/page"
```

### Prepare for Cleanup
```bash
# List all URLs
python 2_list_unique_source_urls.py --output all_urls.txt

# Find orphaned documents
python 7_compare_with_hash_file.py

# Search for specific patterns to delete
python 6_search_by_metadata.py --url-contains "old-domain"
```

## Tips

- All scripts support `--verbose` for detailed logging
- Scripts automatically detect Docker vs. localhost Qdrant connection
- Use `--dry-run` patterns in sync scripts before making changes
- Results are logged to stdout - redirect to save output:
  ```bash
  python 5_collection_stats.py > stats_report.txt
  ```

## Related Scripts

For database manipulation (not just querying), see:
- `../Vector_DB_Manipulation/sync_vectordb.py` - Sync with scraper hash file
- `../Vector_DB_Manipulation/delete_by_urls.py` - Bulk delete by URL list

## Metadata Schema Reference

Documents in Qdrant have these metadata fields:

| Field | Description |
|-------|-------------|
| `text` | Chunk text content |
| `source_file` | Sanitized filename (e.g., `about_history.md`) |
| `source_url` | Original URL (e.g., `https://wichita.edu/about/history.php`) |
| `chunk_index` | Index of chunk within document |
| `content_hash` | SHA256 hash from scraper (for change detection) |
| `file_path` | Relative path from docs root |
| `headings` | Heading hierarchy (comma-separated) |

---

**Need help?** Check the individual script docstrings or run with `--help` flag.
