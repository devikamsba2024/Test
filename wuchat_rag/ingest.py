"""Document ingestion: load Markdown and PDF files and chunk them for vector storage.

Reads documents from the configured DOCS_ROOT folder, extracts text from Markdown and PDF files,
and chunks them with configurable size and overlap.
"""

import logging
import re
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass

from .config import settings
from .security import safe_filename

logger = logging.getLogger(__name__)

try:
    from pypdf import PdfReader
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    logger.warning("pypdf not available - PDF support disabled")


@dataclass
class DocumentChunk:
    """Represents a chunk of text from a document with metadata."""
    text: str
    source_file: str
    chunk_index: int
    page_number: Optional[int] = None
    start_char: Optional[int] = None
    end_char: Optional[int] = None


def clean_markdown_text(text: str) -> str:
    """Convert Markdown to clean, LLM-friendly text while preserving markdown formatting.
    
    This function processes markdown files to create clean, readable text that:
    - Preserves markdown formatting (headings, emphasis, lists) for better LLM understanding
    - Extracts and preserves ONLY the Source URL (removes all other links)
    - Optimizes for embedding models and LLM understanding
    - Keeps markdown structure to help LLM identify important information
    
    Processing steps:
    - First extracts the Source URL (marked as **Source:** or Source:)
    - Preserves markdown formatting (headings, bold, italic)
    - Removes all links except the Source URL (keeps link text)
    - Adds Source URL at the end if found
    - Preserves list structure and markdown syntax
    - Removes excessive whitespace
    
    Args:
        text: Raw markdown content
        
    Returns:
        Cleaned markdown text optimized for LLM consumption with only Source URL preserved
    """
    # First, extract Source URL before processing
    source_url = None
    source_pattern = r'\*\*Source:\*\*\s*(https?://[^\s\)]+|www\.[^\s\)]+)'
    source_match = re.search(source_pattern, text, re.IGNORECASE)
    if not source_match:
        # Try without bold markers
        source_pattern = r'Source:\s*(https?://[^\s\)]+|www\.[^\s\)]+)'
        source_match = re.search(source_pattern, text, re.IGNORECASE)
    if source_match:
        source_url = source_match.group(1)
        # Normalize URL
        if source_url.startswith('www.'):
            source_url = 'https://' + source_url
    
    # Preserve markdown formatting - only remove links and clean up
    # Remove markdown links [text](url) -> text (keep the text, remove the URL)
    text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
    
    # KEEP markdown emphasis: **bold** and *italic* (preserved for LLM)
    # (No removal - keeping markdown formatting)
    
    # KEEP markdown headings: # Heading (preserved for LLM structure understanding)
    # (No removal - keeping markdown formatting)
    
    # Remove horizontal rules (decorative, not semantic)
    text = re.sub(r'^---+$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\*\*\*+$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^___+$', '', text, flags=re.MULTILINE)
    
    # Remove markdown images: ![alt](url) -> alt (keep alt text if available)
    text = re.sub(r'!\[([^\]]*)\]\([^\)]+\)', r'\1', text)
    
    # Clean up the text while preserving markdown structure
    lines = []
    for line in text.split('\n'):
        # Remove excessive whitespace (but preserve markdown syntax)
        line = line.rstrip()  # Only strip trailing whitespace, keep leading for markdown lists
        
        # Skip empty lines (but keep single empty lines for structure)
        if not line.strip():
            if lines and lines[-1].strip():  # Don't add multiple empty lines
                lines.append('')
            continue
        
        # Preserve markdown structure - don't modify headings or lists
        # Headings already have # markers, lists have - or * or numbers
        lines.append(line)
    
    # Merge list items that span multiple lines
    # This preserves program listings like "Business Analytics:\n— Master of Science"
    result = '\n'.join(lines)
    result = re.sub(
        r'([A-Za-z][A-Za-z ]+?):\n\s*([—–-]\s+[^\n]+)',
        r'\1: \2',
        result,
        flags=re.MULTILINE
    )
    lines = result.split('\n')
    
    # Join and clean up multiple spaces
    result = '\n'.join(lines)
    
    # Remove all URLs except Source URL
    if source_url:
        # Remove all URLs from the text
        result = re.sub(r'https?://[^\s\)]+', '', result)
        result = re.sub(r'www\.[^\s\)]+', '', result)
        # Remove mailto links (keep email addresses without mailto:)
        result = re.sub(r'mailto:[^\s\)]+', '', result)
        # Remove empty parentheses left behind from URLs
        result = re.sub(r'\(\s*\)', '', result)
        result = re.sub(r'\s+\(\)', '', result)  # Remove ' ()' patterns
        # Clean up resulting double spaces
        result = re.sub(r'[ \t]+', ' ', result)
        # Add Source URL at the end if not already present
        if f'Source: {source_url}' not in result:
            result = result + f'\n\nSource: {source_url}'
    else:
        # No source URL found, just clean up URLs generally
        # Remove all URLs
        result = re.sub(r'https?://[^\s\)]+', '', result)
        result = re.sub(r'www\.[^\s\)]+', '', result)
        result = re.sub(r'mailto:[^\s\)]+', '', result)
        # Remove empty parentheses
        result = re.sub(r'\(\s*\)', '', result)
    
    # Clean up multiple spaces and newlines
    result = re.sub(r'[ \t]+', ' ', result)  # Multiple spaces to single
    result = re.sub(r'\n{3,}', '\n\n', result)  # Multiple newlines to double
    
    return result.strip()


def load_markdown(file_path: Path) -> tuple[str, Optional[str]]:
    """Extract and clean text from a Markdown file for optimal LLM consumption.
    
    This function reads markdown files and converts them to clean, structured text
    that is optimized for:
    - Embedding models (better semantic understanding)
    - LLM context (readable, structured information)
    - RAG retrieval (content-focused, not formatting-focused)
    
    Args:
        file_path: Path to Markdown file
        
    Returns:
        Tuple of (cleaned text content, source_url) optimized for LLM/RAG
        
    Raises:
        ValueError: If file cannot be read
    """
    try:
        # Read raw markdown
        with open(file_path, "r", encoding="utf-8") as file:
            raw_content = file.read()
        
        if not raw_content.strip():
            raise ValueError(f"Markdown file is empty: {file_path}")
        
        # Extract Source URL first
        source_url = None
        source_pattern = r'\*\*Source:\*\*\s*(https?://[^\s\)]+|www\.[^\s\)]+)'
        source_match = re.search(source_pattern, raw_content, re.IGNORECASE)
        if not source_match:
            source_pattern = r'Source:\s*(https?://[^\s\)]+|www\.[^\s\)]+)'
            source_match = re.search(source_pattern, raw_content, re.IGNORECASE)
        if source_match:
            source_url = source_match.group(1)
            if source_url.startswith('www.'):
                source_url = 'https://' + source_url
        
        # Clean markdown to plain text (best for LLM)
        clean_content = clean_markdown_text(raw_content)
        
        if not clean_content.strip():
            raise ValueError(f"No readable content extracted from Markdown: {file_path}")
        
        logger.info(
            f"Successfully loaded and cleaned Markdown: {file_path.name} "
            f"({len(raw_content)} -> {len(clean_content)} chars)"
        )
        return clean_content, source_url
    
    except UnicodeDecodeError:
        # Try latin-1 encoding as fallback
        try:
            with open(file_path, "r", encoding="latin-1") as file:
                raw_content = file.read()
            
            if not raw_content.strip():
                raise ValueError(f"Markdown file is empty: {file_path}")
            
            # Extract Source URL
            source_url = None
            source_pattern = r'\*\*Source:\*\*\s*(https?://[^\s\)]+|www\.[^\s\)]+)'
            source_match = re.search(source_pattern, raw_content, re.IGNORECASE)
            if not source_match:
                source_pattern = r'Source:\s*(https?://[^\s\)]+|www\.[^\s\)]+)'
                source_match = re.search(source_pattern, raw_content, re.IGNORECASE)
            if source_match:
                source_url = source_match.group(1)
                if source_url.startswith('www.'):
                    source_url = 'https://' + source_url
            
            clean_content = clean_markdown_text(raw_content)
            
            if not clean_content.strip():
                raise ValueError(f"No readable content extracted from Markdown: {file_path}")
            
            logger.warning(f"Loaded Markdown with latin-1 encoding: {file_path.name}")
            logger.info(
                f"Successfully loaded and cleaned Markdown: {file_path.name} "
                f"({len(raw_content)} -> {len(clean_content)} chars)"
            )
            return clean_content, source_url
        except Exception as e:
            logger.error(f"Failed to load Markdown {file_path}: {e}")
            raise ValueError(f"Could not read Markdown file: {file_path}") from e
    
    except Exception as e:
        logger.error(f"Failed to load Markdown {file_path}: {e}")
        raise ValueError(f"Could not read Markdown file: {file_path}") from e


def chunk_text_markdown(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    source_file: str,
    source_url: Optional[str] = None
) -> List[DocumentChunk]:
    """Chunk Markdown text with optimized strategy for structured content.
    
    For Markdown files, uses a strategy optimized for structured content:
    - Uses larger chunks (Markdown has better structure than PDFs)
    - Better preserves list items and program listings
    - Maintains semantic coherence
    - Adds Source URL to each chunk if available
    
    Args:
        text: Full text to chunk
        chunk_size: Target size for each chunk (characters)
        chunk_overlap: Number of characters to overlap between chunks
        source_file: Name of source file for metadata
        source_url: Optional source URL to add to each chunk
        
    Returns:
        List of DocumentChunk objects
    """
    # For Markdown, use larger chunks (better structure than PDFs)
    # Increase chunk size by 100% for markdown files (1000 chars instead of 500)
    # This helps preserve program listings together in comprehensive lists
    effective_chunk_size = min(int(chunk_size * 2.0), settings.MAX_CHUNK_SIZE)
    effective_overlap = min(chunk_overlap, effective_chunk_size // 5)  # Reduced overlap for markdown
    
    # Use the same smart boundary detection but with larger chunks
    chunks = chunk_text(
        text=text,
        chunk_size=effective_chunk_size,
        chunk_overlap=effective_overlap,
        source_file=source_file
    )
    
    # Add Source URL to each chunk if available
    if source_url:
        for chunk in chunks:
            # Add Source URL at the end of chunk text if not already present
            if f'Source: {source_url}' not in chunk.text:
                chunk.text = chunk.text + f'\n\nSource: {source_url}'
    
    return chunks


def chunk_text(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    source_file: str
) -> List[DocumentChunk]:
    """Split text into overlapping chunks with smart boundary detection.
    
    Improved chunking that preserves:
    - List items (doesn't split program listings)
    - Complete sentences
    - Paragraph structure
    - Program/degree listings
    
    Args:
        text: Full text to chunk
        chunk_size: Target size for each chunk (characters)
        chunk_overlap: Number of characters to overlap between chunks
        source_file: Name of source file for metadata
        
    Returns:
        List of DocumentChunk objects
        
    Security: Validates chunk_size against MAX_CHUNK_SIZE limit.
    """
    # Security: Enforce maximum chunk size
    effective_chunk_size = min(chunk_size, settings.MAX_CHUNK_SIZE)
    if chunk_size != effective_chunk_size:
        logger.warning(f"Chunk size {chunk_size} exceeds limit, using {effective_chunk_size}")
    
    effective_overlap = min(chunk_overlap, effective_chunk_size // 2)
    
    chunks = []
    start = 0
    chunk_index = 0
    
    while start < len(text):
        end = min(start + effective_chunk_size, len(text))
        
        # Smart boundary detection (only if not at end of text)
        if end < len(text):
            # Priority 1: Try to break at list item boundaries (preserve program listings)
            # Look for bullet points, numbered lists, or markdown list items
            last_list_marker = max(
                text.rfind("\n*", start, end),
                text.rfind("\n-", start, end),
                text.rfind("\n•", start, end),
                text.rfind("\n  -", start, end),  # Indented list items
                text.rfind("\n  *", start, end)
            )
            
            # Priority 2: Try to break at paragraph boundaries (double newline)
            last_paragraph = text.rfind("\n\n", start, end)
            
            # Priority 3: Try to break at sentence boundaries
            last_period = text.rfind(".", start, end)
            last_newline = text.rfind("\n", start, end)
            
            # Priority 4: Try to break at other sentence endings
            last_sentence_end = max(
                text.rfind("!", start, end),
                text.rfind("?", start, end),
                text.rfind(":", start, end)  # Colons often end program listings
            )
            
            # Choose best break point (preserve list items if possible)
            candidates = [
                (last_list_marker, 1.0),  # Highest priority: preserve list items
                (last_paragraph, 0.9),     # High priority: preserve paragraphs
                (last_period, 0.7),        # Medium priority: sentence boundaries
                (last_sentence_end, 0.6),  # Medium priority: other sentence endings
                (last_newline, 0.5)        # Lower priority: any newline
            ]
            
            # Filter candidates that are reasonable (not too early)
            valid_candidates = [
                (pos, priority) for pos, priority in candidates
                if pos > start + (effective_chunk_size * 0.3)  # At least 30% into chunk
            ]
            
            if valid_candidates:
                # Sort by priority and position
                valid_candidates.sort(key=lambda x: (x[1], x[0]), reverse=True)
                best_break = valid_candidates[0][0]
                if best_break > start:
                    # Check if breaking at a colon that's part of a list item
                    # Look ahead to see if next line is a continuation (starts with — or em dash)
                    if text[best_break] == ':':
                        # Check if there's a newline after the colon and next line starts with —
                        next_newline = text.find('\n', best_break)
                        if next_newline != -1 and next_newline < end:
                            next_line_start = next_newline + 1
                            # Look for em dash or similar continuation markers
                            if (next_line_start < len(text) and 
                                (text[next_line_start:next_line_start+3] == ' —' or
                                 text[next_line_start:next_line_start+2] == '—' or
                                 text[next_line_start:next_line_start+2] == '- ')):
                                # Include the continuation line
                                next_line_end = text.find('\n', next_line_start)
                                if next_line_end != -1 and next_line_end < start + effective_chunk_size:
                                    end = next_line_end
                                    best_break = next_line_end  # Adjust break point
                    
                    # Move past the break marker
                    if text[best_break] in ['\n', '*', '-', '•']:
                        # Skip past list markers
                        end = best_break + 1
                        while end < len(text) and text[end] in [' ', '\t', '*', '-', '•']:
                            end += 1
                    else:
                        end = best_break + 1
        
        chunk_text_content = text[start:end].strip()
        
        if chunk_text_content:
            chunks.append(DocumentChunk(
                text=chunk_text_content,
                source_file=source_file,
                chunk_index=chunk_index,
                start_char=start,
                end_char=end
            ))
            chunk_index += 1
        
        # Move start position with overlap
        # Ensure we always advance (prevent infinite loop)
        new_start = max(start + 1, end - effective_overlap)
        if new_start <= start:
            # Safety: force advancement if somehow we didn't advance
            new_start = end
        
        start = new_start
        
        # Safety: prevent infinite loop
        if start >= len(text):
            break
    
    logger.debug(f"Created {len(chunks)} chunks from {source_file}")
    return chunks


def chunk_text_markdown(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    source_file: str,
    source_url: Optional[str] = None
) -> List[DocumentChunk]:
    """Chunk Markdown text with optimized strategy for structured content.
    
    For Markdown files, uses a strategy optimized for structured content:
    - Uses larger chunks (Markdown has better structure than PDFs)
    - Better preserves list items and program listings
    - Maintains semantic coherence
    - Adds Source URL to each chunk if available
    
    Args:
        text: Full text to chunk
        chunk_size: Target size for each chunk (characters)
        chunk_overlap: Number of characters to overlap between chunks
        source_file: Name of source file for metadata
        source_url: Optional source URL to add to each chunk
        
    Returns:
        List of DocumentChunk objects
    """
    # For Markdown, use larger chunks (better structure than PDFs)
    # Increase chunk size by 100% for markdown files (1000 chars instead of 500)
    # This helps preserve program listings together in comprehensive lists
    effective_chunk_size = min(int(chunk_size * 2.0), settings.MAX_CHUNK_SIZE)
    effective_overlap = min(chunk_overlap, effective_chunk_size // 5)  # Reduced overlap for markdown
    
    # Use the same smart boundary detection but with larger chunks
    chunks = chunk_text(
        text=text,
        chunk_size=effective_chunk_size,
        chunk_overlap=effective_overlap,
        source_file=source_file
    )
    
    # Add Source URL to each chunk if available
    if source_url:
        for chunk in chunks:
            # Add Source URL at the end of chunk text if not already present
            if f'Source: {source_url}' not in chunk.text:
                chunk.text = chunk.text + f'\n\nSource: {source_url}'
    
    return chunks


def load_pdf(file_path: Path) -> tuple[str, Optional[str]]:
    """Extract text from a PDF file.
    
    Args:
        file_path: Path to PDF file
        
    Returns:
        Tuple of (extracted text content, source_url)
        Note: PDFs don't have Source URL extraction, so source_url will be None
        
    Raises:
        ValueError: If PDF cannot be read or pypdf is not available
    """
    if not PDF_AVAILABLE:
        raise ValueError("PDF support not available - pypdf library not installed")
    
    try:
        reader = PdfReader(file_path)
        text_parts = []
        
        # Extract text from each page
        for page_num, page in enumerate(reader.pages, start=1):
            try:
                page_text = page.extract_text()
                if page_text.strip():
                    text_parts.append(page_text)
            except Exception as e:
                logger.warning(f"Error extracting text from page {page_num} of {file_path.name}: {e}")
                continue
        
        if not text_parts:
            raise ValueError(f"No text content extracted from PDF: {file_path}")
        
        full_text = "\n\n".join(text_parts)
        
        # Clean up the text
        # Remove excessive whitespace
        full_text = re.sub(r'\s+', ' ', full_text)
        # Restore paragraph breaks (double newlines)
        full_text = re.sub(r'\.\s+([A-Z])', r'.\n\n\1', full_text)
        
        logger.info(
            f"Successfully loaded PDF: {file_path.name} "
            f"({len(reader.pages)} pages, {len(full_text)} chars)"
        )
        
        return full_text, None  # PDFs don't have Source URL
    
    except Exception as e:
        logger.error(f"Failed to load PDF {file_path}: {e}")
        raise ValueError(f"Could not read PDF file: {file_path}") from e


def chunk_text_pdf(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    source_file: str
) -> List[DocumentChunk]:
    """Chunk PDF text using standard chunking (no 2x multiplier).
    
    PDFs use the base chunk size since they don't have the same structure
    as Markdown files.
    
    Args:
        text: Full text from PDF
        chunk_size: Target size for each chunk (characters)
        chunk_overlap: Number of characters to overlap between chunks
        source_file: Name of source file for metadata
        
    Returns:
        List of DocumentChunk objects
    """
    # For PDFs, use base chunk size (no 2x multiplier)
    effective_chunk_size = min(chunk_size, settings.MAX_CHUNK_SIZE)
    effective_overlap = min(chunk_overlap, effective_chunk_size // 2)
    
    # Use the standard chunk_text function
    chunks = chunk_text(
        text=text,
        chunk_size=effective_chunk_size,
        chunk_overlap=effective_overlap,
        source_file=source_file
    )
    
    return chunks


def load_documents_from_folder(docs_folder: Optional[Path] = None) -> List[DocumentChunk]:
    """Load all Markdown and PDF documents from the configured folder and chunk them.
    
    Recursively searches subdirectories for .md and .pdf files.
    
    Args:
        docs_folder: Optional override for docs folder (must be within allowed path)
        
    Returns:
        List of all document chunks ready for embedding
        
    Security: Only loads from configured DOCS_ROOT, no arbitrary paths.
    """
    if docs_folder is None:
        docs_folder = settings.DOCS_ROOT
    else:
        # Security: Validate path is safe (prevent directory traversal)
        from .security import validate_path_safe
        docs_folder = validate_path_safe(settings.DOCS_ROOT, str(docs_folder.relative_to(settings.DOCS_ROOT)))
    
    if not docs_folder.exists():
        logger.warning(f"Documents folder does not exist: {docs_folder}")
        return []
    
    if not docs_folder.is_dir():
        raise ValueError(f"Document path is not a directory: {docs_folder}")
    
    all_chunks = []
    
    # Find all Markdown and PDF files (recursively)
    markdown_files = list(docs_folder.rglob("*.md"))
    pdf_files = list(docs_folder.rglob("*.pdf")) if PDF_AVAILABLE else []
    
    if len(markdown_files) == 0 and len(pdf_files) == 0:
        logger.warning(f"No Markdown or PDF files found in {docs_folder}")
        return []
    
    logger.info(f"Found {len(markdown_files)} Markdown file(s) and {len(pdf_files)} PDF file(s) in {docs_folder}")
    
    # Process Markdown files (use markdown-specific chunking)
    for md_file in markdown_files:
        try:
            # Extract text and Source URL
            text, source_url = load_markdown(md_file)
            
            # Get relative path for source file name (to include subdirectory info)
            try:
                rel_path = md_file.relative_to(docs_folder)
                source_file = safe_filename(str(rel_path).replace("/", "_"))
            except ValueError:
                source_file = safe_filename(md_file.name)
            
            # Chunk the text (markdown-optimized chunking with Source URL)
            file_chunks = chunk_text_markdown(
                text=text,
                chunk_size=settings.CHUNK_SIZE,
                chunk_overlap=settings.CHUNK_OVERLAP,
                source_file=source_file,
                source_url=source_url
            )
            
            all_chunks.extend(file_chunks)
            logger.info(f"Created {len(file_chunks)} chunks from {md_file.name}")
            
        except Exception as e:
            logger.error(f"Error processing Markdown file {md_file}: {e}")
            continue
    
    # Process PDF files (use standard chunking)
    for pdf_file in pdf_files:
        try:
            # Extract text from PDF
            text, source_url = load_pdf(pdf_file)
            
            # Get relative path for source file name
            try:
                rel_path = pdf_file.relative_to(docs_folder)
                source_file = safe_filename(str(rel_path).replace("/", "_"))
            except ValueError:
                source_file = safe_filename(pdf_file.name)
            
            # Chunk the text (standard chunking for PDFs)
            file_chunks = chunk_text_pdf(
                text=text,
                chunk_size=settings.CHUNK_SIZE,
                chunk_overlap=settings.CHUNK_OVERLAP,
                source_file=source_file
            )
            
            all_chunks.extend(file_chunks)
            logger.info(f"Created {len(file_chunks)} chunks from {pdf_file.name}")
            
        except Exception as e:
            logger.error(f"Error processing PDF file {pdf_file}: {e}")
            continue
    
    logger.info(f"Total chunks created: {len(all_chunks)}")
    return all_chunks
