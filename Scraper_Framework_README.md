# Wichita University Web Scraper System

A production-grade web scraping system designed for extracting, processing, and maintaining content from the Wichita University website. This system supports incremental scraping with change detection, JavaScript rendering, and generates clean Markdown output optimized for RAG/LLM pipelines.

---

## Table of Contents

- [System Overview](#system-overview)
- [Architecture](#architecture)
- [Core Components](#core-components)
- [How Crawling Works](#how-crawling-works)
- [URL Management](#url-management)
- [Tabular Structure Preservation](#tabular-structure-preservation)
- [Hash Management & Change Detection](#hash-management--change-detection)
- [Content Classification & QA Generation](#content-classification--qa-generation)
- [Directory Structure](#directory-structure)
- [Command Reference](#command-reference)
- [Data Statistics](#data-statistics)

---

## System Overview

This scraper system is built to:

1. **Handle JavaScript-heavy pages** - Uses Playwright for browser-based rendering
2. **Detect changes efficiently** - SHA256 hashing prevents redundant scraping
3. **Preserve content structure** - Tables, lists, and headings converted to clean Markdown
4. **Support incremental updates** - Only re-scrape pages that have changed
5. **Generate training data** - Create synthetic Q&A pairs for LLM fine-tuning

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           INPUT LAYER                                       │
├─────────────────────────────────────────────────────────────────────────────┤
│  Consolidated_URLs.txt (25,198 URLs)                                        │
│  ↓                                                                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                         SCRAPING LAYER                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│  ┌──────────────────────┐    ┌──────────────────────┐                       │
│  │ Scraper_Without_PDFs │    │    scraper_v3.py     │                       │
│  │    (HTML only)       │    │  (HTML + PDF extract)│                       │
│  └──────────┬───────────┘    └──────────┬───────────┘                       │
│             │                           │                                   │
│             ▼                           ▼                                   │
│  ┌──────────────────────────────────────────────────────────────┐           │
│  │                    Playwright (Chromium)                     │           │
│  │         JavaScript Rendering + Network Wait                  │           │
│  └──────────────────────────────────────────────────────────────┘           │
│             │                                                               │
│             ▼                                                               │
│  ┌──────────────────────────────────────────────────────────────┐           │
│  │                 BeautifulSoup (HTML Parser)                  │           │
│  │    Element extraction, navigation removal, table parsing     │           │
│  └──────────────────────────────────────────────────────────────┘           │
│             │                                                               │
├─────────────┼───────────────────────────────────────────────────────────────┤
│             ▼           PROCESSING LAYER                                    │
├─────────────────────────────────────────────────────────────────────────────┤
│  ┌──────────────────────┐    ┌──────────────────────┐                       │
│  │  HTML → Markdown     │    │   Table Converter    │                       │
│  │    Conversion        │    │  (Preserves Layout)  │                       │
│  └──────────┬───────────┘    └──────────┬───────────┘                       │
│             │                           │                                   │
│             ▼                           ▼                                   │
│  ┌──────────────────────────────────────────────────────────────┐           │
│  │              SHA256 Hash Computation                         │           │
│  └──────────────────────────────────────────────────────────────┘           │
│             │                                                               │
├─────────────┼───────────────────────────────────────────────────────────────┤
│             ▼           OUTPUT LAYER                                        │
├─────────────────────────────────────────────────────────────────────────────┤
│  ┌────────────────────┐  ┌────────────────────┐  ┌────────────────────┐     │
│  │   Markdown Files   │  │   Hash Database    │  │    Error Logs      │     │
│  │ scraped_data_*/    │  │ scraped_hashes*.json│ │ scraper_errors.log │     │
│  └────────────────────┘  └────────────────────┘  └────────────────────┘     │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                      CHANGE DETECTION LAYER                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│  url_hash_capturer.py  →  url_hash_comparator.py  →  changed_urls.txt       │
│        (Snapshot)              (Compare)                (Delta)             │
│                                                                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                      OPTIONAL PROCESSING                                    │
├─────────────────────────────────────────────────────────────────────────────┤
│  classify_content.py (vLLM)  →  generate_synthetic_dataset.py (vLLM)        │
│     (Relevance Filter)              (Q&A Pair Generation)                   │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Core Components

### Scraper Scripts

| File | Purpose |
|------|---------|
| `Scraper_Without_PDFs.py` | Main scraper - HTML pages only, skips all PDF links |
| `scraper_v3.py` | Advanced scraper - includes PDF text extraction via PyPDF2 |
| `headersscraper.py` | Legacy variant (for reference) |

### Change Detection Tools

| File | Purpose |
|------|---------|
| `url_hash_capturer.py` | Creates SHA256 hash snapshots of all URLs |
| `url_hash_comparator.py` | Compares baseline vs current snapshots, outputs changed URLs |
| `pipeline.py` | Orchestration script for automated hash workflow |

### Utility Scripts

| File | Purpose |
|------|---------|
| `url_extractor.py` | Extracts source URLs from scraped markdown files |
| `check_dates.py` | Extracts Last-Modified dates from HTTP headers |
| `classify_content.py` | LLM-based content relevance classification |
| `generate_synthetic_dataset.py` | Generates Q&A training pairs from content |

---

## How Crawling Works

### The Scraping Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                    For Each URL in List                         │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
              ┌───────────────────────────────┐
              │  1. Domain Check              │
              │  Is it wichita.edu?           │
              └───────────────┬───────────────┘
                              │ Yes
                              ▼
              ┌───────────────────────────────┐
              │  2. PDF Filter (if enabled)   │
              │  Skip .pdf extensions         │
              └───────────────┬───────────────┘
                              │ Not PDF
                              ▼
              ┌───────────────────────────────┐
              │  3. Hash Lookup               │
              │  Check existing hash DB       │
              │  Compare ETag/Last-Modified   │
              └───────────────┬───────────────┘
                              │ Changed or New
                              ▼
              ┌───────────────────────────────┐
              │  4. Playwright Fetch          │
              │  - Launch headless Chromium   │
              │  - Navigate to URL            │
              │  - Wait for networkidle       │
              │  - Additional 2s wait         │
              │  - Extract page content       │
              └───────────────┬───────────────┘
                              │
                              ▼
              ┌───────────────────────────────┐
              │  5. BeautifulSoup Parse       │
              │  - Remove nav, footer, aside  │
              │  - Remove script, style tags  │
              │  - Extract meaningful content │
              └───────────────┬───────────────┘
                              │
                              ▼
              ┌───────────────────────────────┐
              │  6. Markdown Conversion       │
              │  - Headings → # headers       │
              │  - Tables → pipe format       │
              │  - Lists → bullets/numbers    │
              │  - Links preserved            │
              └───────────────┬───────────────┘
                              │
                              ▼
              ┌───────────────────────────────┐
              │  7. Save & Hash               │
              │  - Add source URL header      │
              │  - Save to hierarchical path  │
              │  - Compute SHA256 hash        │
              │  - Update hash database       │
              └───────────────┬───────────────┘
                              │
                              ▼
              ┌───────────────────────────────┐
              │  8. Rate Limiting             │
              │  Sleep 1 second               │
              └───────────────────────────────┘
```

### Why Playwright?

University websites heavily use JavaScript for:
- Dynamic content loading
- Client-side navigation
- Interactive elements
- AJAX data fetching

**Playwright Configuration:**
```python
browser = playwright.chromium.launch(headless=True)
context = browser.new_context(viewport={'width': 1920, 'height': 1080})
page.goto(url, wait_until='networkidle', timeout=30000)
page.wait_for_timeout(2000)  # Additional wait for late-loading content
```

The `networkidle` state ensures all network requests have completed before extraction.

---

## URL Management

### URL Files

| File | Count | Purpose |
|------|-------|---------|
| `Consolidated_URLs.txt` | 25,198 | Master list of all discovered URLs |
| `firstscraped_urls.txt` | 20,134 | Baseline from initial scrape run |
| `unscraped_urls.txt` | 2,569 | URLs pending processing |

### URL Filtering Rules

1. **Protocol Check**: Must start with `http://` or `https://`
2. **Domain Restriction**: Must be under `wichita.edu`
3. **Extension Filter**: `.pdf` links skipped in no-PDF variant
4. **Deduplication**: Hash database prevents re-processing identical content

### Batch Processing

URLs can be processed in ranges for parallelization:

```bash
# Process URLs 1-1000
python3 Scraper_Without_PDFs.py --start 1 --end 1000 --url-file Consolidated_URLs.txt

# Process URLs 1001-2000 (in another terminal)
python3 Scraper_Without_PDFs.py --start 1001 --end 2000 --url-file Consolidated_URLs.txt
```

---

## Tabular Structure Preservation

One of the key features is maintaining table structure from HTML to Markdown.

### The `table_to_markdown()` Function

**Input HTML:**
```html
<table>
  <thead>
    <tr><th>Event</th><th>Date</th><th>Location</th></tr>
  </thead>
  <tbody>
    <tr><td>Orientation</td><td>Aug 15</td><td>RSC</td></tr>
    <tr><td>Classes Begin</td><td>Aug 21</td><td>Campus</td></tr>
  </tbody>
</table>
```

**Output Markdown:**
```markdown
| Event | Date | Location |
|---|---|---|
| Orientation | Aug 15 | RSC |
| Classes Begin | Aug 21 | Campus |
```

### Conversion Logic

```
1. Extract all <tr> rows from the table
2. For each row, extract text from <td> and <th> cells
3. Normalize column count (pad shorter rows)
4. Detect header row:
   - Contains <th> elements, OR
   - Is inside <thead> tag
5. Build markdown:
   - Row format: | Cell1 | Cell2 | Cell3 |
   - Header separator: |---|---|---|
6. Handle special cases:
   - Escape pipe characters within cells
   - Detect sub-headers (single-cell rows spanning columns)
   - Format sub-headers as **bold** text
```

### Other Structure Preservation

| HTML Element | Markdown Output |
|--------------|-----------------|
| `<h1>` - `<h6>` | `#` - `######` headers |
| `<ul><li>` | `- ` bullet points |
| `<ol><li>` | `1. ` numbered lists |
| `<a href="...">` | `[text](url)` links |
| `<strong>`, `<b>` | `**bold**` |
| `<em>`, `<i>` | `*italic*` |
| `<code>` | `` `code` `` |

### Navigation Removal

These elements are stripped to extract only meaningful content:
- `<nav>` - Navigation menus
- `<footer>` - Page footers
- `<aside>` - Sidebars
- `<script>` - JavaScript code
- `<style>` - CSS styles
- Elements with class containing "nav", "menu", "sidebar"

---

## Hash Management & Change Detection

### Hash Database Structure

**File:** `scraped_hashes_no_pdfs.json` (or `scraped_hashes.json` for PDF variant)

```json
{
  "https://www.wichita.edu/about/history.php": {
    "ETag": "\"abc123\"",
    "Last-Modified": "Wed, 15 Jan 2025 10:30:00 GMT",
    "SHA256": "8836c1205ae3619dadfc35674786c16afe2b885605383f19c04114267c0ce398"
  },
  "https://www.wichita.edu/academics/programs.php": {
    "ETag": null,
    "Last-Modified": null,
    "SHA256": "a1b2c3d4e5f6..."
  }
}
```

### Three-Layer Change Detection

```
┌─────────────────────────────────────────────────────────────────┐
│                   Change Detection Flow                         │
└─────────────────────────────────────────────────────────────────┘

       URL to Check
            │
            ▼
    ┌───────────────┐
    │ Layer 1: ETag │  ←── Fast HTTP HEAD request
    │   Changed?    │      Compare with stored ETag
    └───────┬───────┘
            │
      No Change ──────────────────────┐
            │                         │
      Changed/Missing                 │
            ▼                         │
    ┌────────────────────┐            │
    │ Layer 2:           │            │
    │ Last-Modified      │  ←── Check HTTP header
    │   Changed?         │      Compare with stored date
    └───────┬────────────┘            │
            │                         │
      No Change ──────────────────────┤
            │                         │
      Changed/Missing                 │
            ▼                         │
    ┌────────────────────┐            │
    │ Layer 3: SHA256    │            │
    │ Content Hash       │  ←── Fetch full content
    │   Changed?         │      Compute and compare hash
    └───────┬────────────┘            │
            │                         │
      No Change ──────────────────────┤
            │                         │
      Changed                         │
            ▼                         ▼
    ┌──────────────┐           ┌──────────────┐
    │  RE-SCRAPE   │           │    SKIP      │
    │  Update DB   │           │  (No Change) │
    └──────────────┘           └──────────────┘
```

### Why SHA256?

- **ETag/Last-Modified are unreliable**: Not all servers implement them correctly
- **Content-based detection**: Detects actual changes regardless of headers
- **Deterministic**: Same content always produces same hash
- **Fast comparison**: 64-character string comparison

### Change Detection Workflow

```bash
# Step 1: Create baseline snapshot
python3 url_hash_capturer.py --output baseline_2025_01.xlsx --parallel

# Step 2: Wait for some time (days/weeks/months)

# Step 3: Create current snapshot
python3 url_hash_capturer.py --output current_2025_02.xlsx --parallel

# Step 4: Compare and get changed URLs
python3 url_hash_comparator.py \
  --baseline baseline_2025_01.xlsx \
  --current current_2025_02.xlsx

# Step 5: Re-scrape only changed content
python3 scraper_v3.py --url-file changed_urls.txt --force
```

### Comparator Outputs

| Output File | Contents |
|-------------|----------|
| `changed_urls.txt` | URLs where content hash changed |
| `changed_urls_new.txt` | URLs that didn't exist in baseline |
| `changed_urls_removed.txt` | URLs that no longer exist |
| `changed_urls_report.xlsx` | Detailed comparison report |

---

## Content Classification & QA Generation

### Content Classification (`classify_content.py`)

Uses a local vLLM deployment with Gemma-27B model to classify content relevance.

**Process:**
1. Read each markdown file
2. Extract source URL and content
3. Send to vLLM endpoint with classification prompt
4. Receive: `RELEVANT` or `IRRELEVANT`
5. Output: `content_classification_report.csv`

**Use Case:** Filter out pages with no useful information (error pages, empty pages, navigation-only pages).

### Synthetic QA Generation (`generate_synthetic_dataset.py`)

Generates question-answer pairs for LLM fine-tuning.

**Question Count by Word Count:**
| Content Length | Questions Generated |
|----------------|---------------------|
| < 400 words | 4 questions |
| 400-800 words | 6 questions |
| > 800 words | 9 questions |

**Output Format:**
```csv
url,question,answer
https://wichita.edu/...,What are the admission requirements?,The admission requirements include... For more information, visit: https://wichita.edu/...
```

**Dataset Size:** ~395,000 Q&A pairs generated

---

## Directory Structure

### Output Organization

Scraped content mirrors the URL path structure:

```
scraped_data_no_pdfs/
├── about/
│   ├── history/
│   │   └── history.md
│   ├── leadership/
│   │   └── president.md
│   └── mission.md
├── academics/
│   ├── colleges/
│   │   ├── business/
│   │   ├── engineering/
│   │   ├── fine_arts/
│   │   └── liberal_arts/
│   └── programs.md
├── admissions/
│   ├── undergraduate/
│   ├── graduate/
│   └── international/
├── services/
│   ├── library/
│   ├── counseling/
│   └── career/
├── student_life/
│   ├── housing/
│   ├── dining/
│   └── organizations/
└── research/
    ├── centers/
    └── grants/
```

### File Naming Convention

**URL:** `https://www.wichita.edu/academics/programs/engineering.php`

**Path Breakdown:**
```
Domain:    wichita.edu (ignored)
Path:      /academics/programs/engineering.php
           ↓
Folder:    scraped_data_no_pdfs/academics/programs/
Filename:  engineering.md
```

**Safe Path Handling:**
- Special characters removed
- Spaces replaced with underscores
- Query parameters encoded or truncated

---

## Command Reference

### Basic Scraping

```bash
# Scrape all URLs (HTML only)
python3 Scraper_Without_PDFs.py --url-file Consolidated_URLs.txt

# Scrape with PDF extraction
python3 scraper_v3.py --url-file Consolidated_URLs.txt

# Scrape specific range
python3 Scraper_Without_PDFs.py --start 1 --end 500 --url-file Consolidated_URLs.txt

# Force re-scrape (ignore hash cache)
python3 scraper_v3.py --url-file urls.txt --force
```

### Hash Management

```bash
# Create hash snapshot (sequential)
python3 url_hash_capturer.py --output snapshot.xlsx

# Create hash snapshot (parallel - faster)
python3 url_hash_capturer.py --output snapshot.xlsx --parallel --workers 10

# Compare snapshots
python3 url_hash_comparator.py --baseline old.xlsx --current new.xlsx
```

### Content Processing

```bash
# Classify content relevance
python3 classify_content.py

# Generate Q&A dataset
python3 generate_synthetic_dataset.py

# Extract URLs from markdown files
python3 url_extractor.py --input-dir scraped_data_no_pdfs --output extracted_urls.txt
```

---

## Data Statistics

| Metric | Value |
|--------|-------|
| Total URLs in Master List | 25,198 |
| URLs Successfully Scraped | 20,110 |
| Markdown Files Generated | 20,234 |
| Total Content Size | 161 MB |
| Average File Size | ~8 KB |
| Hash Database Entries | 20,110 |
| Pending URLs | 2,569 |
| Synthetic Q&A Pairs | ~395,000 |

---

## Key Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| `playwright` | - | Browser automation, JavaScript rendering |
| `beautifulsoup4` | - | HTML parsing and element extraction |
| `requests` | - | HTTP requests (HEAD for metadata) |
| `PyPDF2` | - | PDF text extraction |
| `pandas` | - | Excel I/O, data manipulation |
| `hashlib` | stdlib | SHA256 hash computation |
| `tqdm` | - | Progress bars for long operations |
| `logging` | stdlib | Error logging to files |

---

## Error Handling

### Log Files

| Log File | Contents |
|----------|----------|
| `scraper_errors.log` | General scraping errors |
| `scraper_errors_no_pdfs.log` | PDF-excluded variant errors |
| `hash_capture_errors.log` | Hash snapshot errors |

### Common Error Types

1. **Timeout**: Page takes >30s to load
2. **Navigation Failed**: Invalid URL or server error
3. **Playwright Crash**: Browser process died
4. **Rate Limited**: Too many requests (1s delay mitigates)

### Recovery Strategy

Failed URLs are logged but don't stop the process. Re-run with `--force` flag to retry failed URLs.

---

## Design Decisions

### Why Markdown Output?
- Clean format for RAG/LLM consumption
- Preserves semantic structure (headers, lists, tables)
- Human-readable for manual review
- Smaller than HTML, larger than plain text

### Why Separate PDF Variant?
- PDFs are heavy and slow to process
- Not always needed for text-based RAG
- Separate hash tracking prevents conflicts
- Allows faster iteration cycles

### Why Hierarchical Folders?
- Mirrors URL structure (intuitive navigation)
- Easy to find content by topic
- Matches mental model of website structure

### Why Hash-Based Change Detection?
- Server headers unreliable (ETag, Last-Modified)
- Content-based ensures actual changes detected
- Efficient: avoids re-processing unchanged pages
- Simple: 64-char string comparison

---

## Troubleshooting

### Playwright Not Working
```bash
# Install browsers
playwright install chromium
```

### Hash Database Corrupted
```bash
# Backup and restart
cp scraped_hashes_no_pdfs.json scraped_hashes_no_pdfs.json.bak
# Re-run scraper to rebuild
```

### Out of Memory
- Reduce batch size with `--start` and `--end` flags
- Process in smaller chunks
- Close other applications

### Rate Limited
- Increase sleep time in scraper (currently 1s)
- Use `--parallel` with fewer workers

---

## Quick Start for New Team Members

1. **Understand the URL list**: Start by examining `Consolidated_URLs.txt`
2. **Run a small test**: `python3 Scraper_Without_PDFs.py --start 1 --end 10`
3. **Check output**: Look at files in `scraped_data_no_pdfs/`
4. **Review hash database**: Open `scraped_hashes_no_pdfs.json`
5. **Try change detection**: Follow the hash capture/compare workflow

---

## Contact & Support

For questions about this system, reach out to the team lead or check the commit history for context on specific implementations.
