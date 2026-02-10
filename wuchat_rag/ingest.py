"""Document ingestion: load Markdown and PDF files and chunk them for vector storage.

Reads documents from the configured DOCS_ROOT folder, extracts text from Markdown and PDF files,
and chunks them with configurable size and overlap.
"""

import logging
import re
from pathlib import Path
from typing import List, Optional, Tuple, Tuple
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
    headings: Optional[List[str]] = None  # Heading hierarchy (e.g., ["# Main", "## Section", "### Subsection"])
    content_hash: Optional[str] = None  # SHA256 hash of source document (for incremental sync)
    file_path: Optional[str] = None  # Relative file path from docs root (e.g., "about/history.md")


def clean_markdown_text(text: str) -> str:
    """Convert Markdown to clean text while preserving formatting but removing newlines.
    
    This function processes markdown files to create clean text that:
    - Preserves markdown formatting (headings, bold, italic, lists) for better LLM understanding
    - Extracts and preserves ONLY the Source URL (removes all other links)
    - Removes all newlines (converts to spaces)
    - Removes excessive whitespace
    - Optimizes for embedding models and LLM understanding
    
    Processing steps:
    - First extracts the Source URL (marked as **Source:** or Source:)
    - Preserves markdown formatting (headings #, **bold**, *italic*, lists)
    - Removes all links except the Source URL (keeps link text)
    - Removes all newlines (converts to spaces)
    - Removes all URLs except Source URL
    - Adds Source URL at the end if found
    - Cleans up excessive whitespace
    
    Args:
        text: Raw markdown content
        
    Returns:
        Cleaned text with formatting preserved but newlines removed, only Source URL preserved
    """
    # First, extract Source URL before processing
    # Try multiple formats:
    # 1. Blockquote with markdown link: > **Source:** [url](url)
    # 2. Bold markdown: **Source:** url
    # 3. Plain text: Source: url
    source_url = None
    
    # Pattern 1: Blockquote with markdown link format: > **Source:** [url](url) or > Source: [url](url)
    source_pattern = r'>\s*\*\*Source:\*\*\s*\[(https?://[^\]]+|www\.[^\]]+)\]\(https?://[^\)]+\)'
    source_match = re.search(source_pattern, text, re.IGNORECASE)
    if not source_match:
        source_pattern = r'>\s*Source:\s*\[(https?://[^\]]+|www\.[^\]]+)\]\(https?://[^\)]+\)'
        source_match = re.search(source_pattern, text, re.IGNORECASE)
    
    # Pattern 2: Bold markdown format: **Source:** url
    if not source_match:
        source_pattern = r'\*\*Source:\*\*\s*(https?://[^\s\)]+|www\.[^\s\)]+)'
        source_match = re.search(source_pattern, text, re.IGNORECASE)
    
    # Pattern 3: Plain text format: Source: url
    if not source_match:
        source_pattern = r'Source:\s*(https?://[^\s\)]+|www\.[^\s\)]+)'
        source_match = re.search(source_pattern, text, re.IGNORECASE)
    
    if source_match:
        source_url = source_match.group(1)
        # Normalize URL
        if source_url.startswith('www.'):
            source_url = 'https://' + source_url
    
    # Remove markdown links [text](url) -> text (keep the text, remove the URL)
    text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
    
    # PRESERVE markdown headings (# through ######) - keep them
    # PRESERVE markdown emphasis: **bold** and *italic* - keep them
    # (No removal - keeping markdown formatting)
    
    # Remove horizontal rules (decorative, not semantic)
    text = re.sub(r'^---+$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^\*\*\*+$', '', text, flags=re.MULTILINE)
    text = re.sub(r'^___+$', '', text, flags=re.MULTILINE)
    
    # Remove markdown images: ![alt](url) -> alt (keep alt text if available)
    text = re.sub(r'!\[([^\]]*)\]\([^\)]+\)', r'\1', text)
    
    # PRESERVE list markers (-, *, •, numbers) - keep them for structure
    # (No removal - keeping list formatting)
    
    # Remove all URLs except Source URL
    if source_url:
        # Remove all URLs from the text
        text = re.sub(r'https?://[^\s\)]+', '', text)
        text = re.sub(r'www\.[^\s\)]+', '', text)
        # Remove mailto links
        text = re.sub(r'mailto:[^\s\)]+', '', text)
        # Remove empty parentheses left behind from URLs
        text = re.sub(r'\(\s*\)', '', text)
        text = re.sub(r'\s+\(\)', '', text)
    
    # Remove all newlines - convert to spaces (preserves formatting but removes line breaks)
    text = text.replace('\n', ' ')
    text = text.replace('\r', ' ')
    
    # Clean up excessive whitespace (but preserve single spaces)
    text = re.sub(r'[ \t]+', ' ', text)  # Multiple spaces/tabs to single space
    
    # Add Source URL at the end if found
    if source_url:
        if f'Source: {source_url}' not in text:
            text = text.strip() + f' Source: {source_url}'
    
    return text.strip()


def load_markdown(file_path: Path, return_raw: bool = False) -> tuple[str, Optional[str]]:
    """Extract and clean text from a Markdown file for optimal LLM consumption.
    
    This function reads markdown files and converts them to clean, structured text
    that is optimized for:
    - Embedding models (better semantic understanding)
    - LLM context (readable, structured information)
    - RAG retrieval (content-focused, not formatting-focused)
    
    Args:
        file_path: Path to Markdown file
        return_raw: If True, return raw text (with newlines) for header splitting.
                   If False, return cleaned text (default for backward compatibility).
        
    Returns:
        Tuple of (text content, source_url)
        - If return_raw=True: returns raw text with newlines preserved
        - If return_raw=False: returns cleaned text optimized for LLM/RAG
        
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
        # Try multiple formats:
        # 1. Blockquote with markdown link: > **Source:** [url](url)
        # 2. Bold markdown: **Source:** url
        # 3. Plain text: Source: url
        source_url = None
        
        # Pattern 1: Blockquote with markdown link format: > **Source:** [url](url) or > Source: [url](url)
        source_pattern = r'>\s*\*\*Source:\*\*\s*\[(https?://[^\]]+|www\.[^\]]+)\]\(https?://[^\)]+\)'
        source_match = re.search(source_pattern, raw_content, re.IGNORECASE)
        if not source_match:
            source_pattern = r'>\s*Source:\s*\[(https?://[^\]]+|www\.[^\]]+)\]\(https?://[^\)]+\)'
            source_match = re.search(source_pattern, raw_content, re.IGNORECASE)
        
        # Pattern 2: Bold markdown format: **Source:** url
        if not source_match:
            source_pattern = r'\*\*Source:\*\*\s*(https?://[^\s\)]+|www\.[^\s\)]+)'
            source_match = re.search(source_pattern, raw_content, re.IGNORECASE)
        
        # Pattern 3: Plain text format: Source: url
        if not source_match:
            source_pattern = r'Source:\s*(https?://[^\s\)]+|www\.[^\s\)]+)'
            source_match = re.search(source_pattern, raw_content, re.IGNORECASE)
        
        if source_match:
            source_url = source_match.group(1)
            if source_url.startswith('www.'):
                source_url = 'https://' + source_url
        
        # Return raw text if requested (for header splitting before cleaning)
        if return_raw:
            logger.info(f"Successfully loaded raw Markdown: {file_path.name} ({len(raw_content)} chars)")
            return raw_content, source_url
        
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
            
            # Return raw text if requested (for header splitting before cleaning)
            if return_raw:
                logger.warning(f"Loaded Markdown with latin-1 encoding: {file_path.name}")
                logger.info(f"Successfully loaded raw Markdown: {file_path.name} ({len(raw_content)} chars)")
                return raw_content, source_url
            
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


def split_markdown_by_headers(text: str, source_url: Optional[str] = None) -> List[Tuple[str, List[str]]]:
    """Split markdown text by headers (# through ######) and preserve heading hierarchy.
    
    This function splits markdown documents at header boundaries, preserving the heading
    hierarchy. Each section includes its heading path (e.g., ["# Main", "## Section"]).
    
    Args:
        text: Markdown text to split
        source_url: Optional source URL to prepend to each section
        
    Returns:
        List of tuples: (section_text, heading_hierarchy)
        - section_text: Text content of the section (with source URL if provided)
        - heading_hierarchy: List of headings leading to this section (e.g., ["# Main", "## Section"])
    """
    if not text.strip():
        return []
    
    # Extract source URL from beginning of document if not provided
    extracted_source_url = source_url
    if not extracted_source_url:
        # Try multiple formats (check first 500 chars)
        # Pattern 1: Blockquote with markdown link: > **Source:** [url](url)
        source_pattern = r'>\s*\*\*Source:\*\*\s*\[(https?://[^\]]+|www\.[^\]]+)\]\(https?://[^\)]+\)'
        source_match = re.search(source_pattern, text[:500], re.IGNORECASE)
        if not source_match:
            source_pattern = r'>\s*Source:\s*\[(https?://[^\]]+|www\.[^\]]+)\]\(https?://[^\)]+\)'
            source_match = re.search(source_pattern, text[:500], re.IGNORECASE)
        
        # Pattern 2: Bold or plain format: **Source:** url or Source: url
        if not source_match:
            source_pattern = r'(?:\*\*)?Source:(?:\*\*)?\s*(https?://[^\s\)\n]+|www\.[^\s\)\n]+)'
            source_match = re.search(source_pattern, text[:500], re.IGNORECASE)
        
        if source_match:
            extracted_source_url = source_match.group(1)
            if extracted_source_url.startswith('www.'):
                extracted_source_url = 'https://' + extracted_source_url
    
    # Pattern to match markdown headers (# through ######)
    header_pattern = r'^(#{1,6})\s+(.+)$'
    
    lines = text.split('\n')
    sections: List[Tuple[str, List[str]]] = []
    current_section: List[str] = []
    current_headings: List[str] = []
    
    for line in lines:
        # Check if this line is a header
        header_match = re.match(header_pattern, line.strip())
        
        if header_match:
            # Save previous section if it has content
            if current_section:
                section_text = '\n'.join(current_section).strip()
                if section_text:
                    # Add source URL at the beginning of section if available
                    if extracted_source_url and f'Source: {extracted_source_url}' not in section_text:
                        section_text = f'Source: {extracted_source_url}\n\n{section_text}'
                    sections.append((section_text, current_headings.copy()))
            
            # Start new section
            header_level = len(header_match.group(1))  # Number of # characters
            header_text = header_match.group(2).strip()
            full_header = header_match.group(0)  # Full header line with #
            
            # Update heading hierarchy based on level
            # Remove headings at same or deeper level
            def get_header_level(h: str) -> int:
                match = re.match(r'^#+', h)
                return len(match.group()) if match else 0
            
            current_headings = [h for h in current_headings if get_header_level(h) < header_level]
            # Add new heading
            current_headings.append(full_header)
            
            # Start new section with the header
            current_section = [line]
        else:
            # Add line to current section
            current_section.append(line)
    
    # Don't forget the last section
    if current_section:
        section_text = '\n'.join(current_section).strip()
        if section_text:
            # Add source URL at the beginning of section if available
            if extracted_source_url and f'Source: {extracted_source_url}' not in section_text:
                section_text = f'Source: {extracted_source_url}\n\n{section_text}'
            sections.append((section_text, current_headings.copy()))
    
    # If no headers found, return entire text as one section
    if not sections:
        section_text = text.strip()
        if extracted_source_url and f'Source: {extracted_source_url}' not in section_text:
            section_text = f'Source: {extracted_source_url}\n\n{section_text}'
        sections.append((section_text, []))
    
    return sections


def chunk_text_markdown(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    source_file: str,
    source_url: Optional[str] = None,
    is_raw_text: bool = False
) -> List[DocumentChunk]:
    """Chunk Markdown text using header-based splitting followed by recursive character splitting.
    
    Strategy:
    1. First split by markdown headers (# through ######) to preserve document structure
    2. Clean each section (if raw text provided)
    3. Then apply recursive character splitting within each section
    4. Preserve heading hierarchy in chunk metadata
    5. Ensure source URL is available in every chunk
    
    Args:
        text: Full text to chunk (raw markdown if is_raw_text=True, cleaned if False)
        chunk_size: Target size for each chunk (characters)
        chunk_overlap: Number of characters to overlap between chunks
        source_file: Name of source file for metadata
        source_url: Optional source URL (will be extracted from text if not provided)
        is_raw_text: If True, text is raw markdown (with newlines). If False, text is already cleaned.
        
    Returns:
        List of DocumentChunk objects with heading hierarchy preserved
    """
    # Step 1: Split by headers first (on raw text if available, otherwise on cleaned text)
    # Headers need newlines to be detected, so we split before cleaning
    if is_raw_text:
        # Split by headers on raw text (with newlines)
        header_sections = split_markdown_by_headers(text, source_url)
        # Clean each section after splitting
        header_sections = [
            (clean_markdown_text(section_text), headings)
            for section_text, headings in header_sections
        ]
    else:
        # Text is already cleaned (no newlines), so header splitting won't work well
        # Fall back to treating entire text as one section
        header_sections = split_markdown_by_headers(text, source_url)
    
    # Step 2: Apply recursive character splitting to each section
    effective_chunk_size = min(chunk_size, settings.MAX_CHUNK_SIZE)
    effective_overlap = min(chunk_overlap, effective_chunk_size // 2)
    
    all_chunks: List[DocumentChunk] = []
    global_chunk_index = 0
    
    for section_text, heading_hierarchy in header_sections:
        if not section_text.strip():
            continue
        
        # Stage 2: Further chunking (if needed)
        # Only split if section is larger than CHUNK_SIZE
        # Small sections (< CHUNK_SIZE) are kept as single chunks to avoid over-chunking
        if len(section_text) > effective_chunk_size:
            # Extract source URL from section_text if not already provided
            section_source_url = source_url
            if not section_source_url:
                source_pattern = r'Source:\s*(https?://[^\s\)]+|www\.[^\s\)]+)'
                source_match = re.search(source_pattern, section_text, re.IGNORECASE)
                if source_match:
                    section_source_url = source_match.group(1)
                    if section_source_url.startswith('www.'):
                        section_source_url = 'https://' + section_source_url
            
            # Apply recursive character splitting to this section
            section_chunks = chunk_text(
                text=section_text,
                chunk_size=effective_chunk_size,
                chunk_overlap=effective_overlap,
                source_file=source_file,
                source_url=section_source_url
            )
        else:
            # Section is small enough - keep as single chunk (Stage 2: skip further chunking)
            section_chunks = [DocumentChunk(
                text=section_text,
                source_file=source_file,
                chunk_index=0,  # Will be updated below
                headings=heading_hierarchy.copy() if heading_hierarchy else None  # Stage 3: Store heading hierarchy
            )]
        
        # Stage 3: Extract and store heading hierarchy in all chunks
        # Add heading hierarchy and ensure source URL to each chunk
        for chunk in section_chunks:
            # Add headings metadata (if not already set)
            if chunk.headings is None:
                chunk.headings = heading_hierarchy.copy() if heading_hierarchy else None
            
            # Ensure source URL is present (check if it's already in the text)
            if source_url:
                if f'Source: {source_url}' not in chunk.text:
                    # Add source URL at the beginning if not present
                    chunk.text = f'Source: {source_url}\n\n{chunk.text}'
            
            # Update chunk index
            chunk.chunk_index = global_chunk_index
            global_chunk_index += 1
        
        all_chunks.extend(section_chunks)
    
    logger.debug(f"Created {len(all_chunks)} chunks from {source_file} using header-based splitting")
    return all_chunks


def chunk_text(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    source_file: str,
    source_url: Optional[str] = None
) -> List[DocumentChunk]:
    """Split text into overlapping chunks with smart boundary detection.
    
    Improved chunking that preserves:
    - List items (doesn't split program listings)
    - Complete sentences
    - Paragraph structure
    - Program/degree listings
    - Source URL in every chunk
    
    Args:
        text: Full text to chunk
        chunk_size: Target size for each chunk (characters)
        chunk_overlap: Number of characters to overlap between chunks
        source_file: Name of source file for metadata
        source_url: Optional source URL to add to each chunk
        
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
            # Ensure Source URL is in every chunk
            if source_url and f'Source: {source_url}' not in chunk_text_content:
                chunk_text_content = f'Source: {source_url}\n\n{chunk_text_content}'
            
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
        
        # Stop if we've reached the end or if remaining text is too small
        if new_start >= len(text):
            break
        
        # Stop if remaining text is less than overlap (not enough for a meaningful chunk)
        remaining = len(text) - new_start
        if remaining <= effective_overlap:
            break
        
        start = new_start
    
    logger.debug(f"Created {len(chunks)} chunks from {source_file}")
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


def load_documents_from_folder(docs_folder: Optional[Path] = None, hash_registry=None) -> List[DocumentChunk]:
    """Load all Markdown and PDF documents from the configured folder and chunk them.

    Recursively searches subdirectories for .md and .pdf files.

    Args:
        docs_folder: Optional override for docs folder (must be within allowed path)
        hash_registry: Optional HashRegistry instance for content hash lookup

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

    # Initialize hash registry for content hash lookup if not provided
    if hash_registry is None:
        try:
            from .hash_sync import get_hash_registry
            hash_registry = get_hash_registry()
            hash_registry.load()
        except Exception as e:
            logger.warning(f"Could not load hash registry: {e}. Chunks will not have content_hash.")
            hash_registry = None
    
    if not docs_folder.exists():
        logger.warning(f"Documents folder does not exist: {docs_folder}")
        return []
    
    if not docs_folder.is_dir():
        raise ValueError(f"Document path is not a directory: {docs_folder}")
    
    all_chunks = []
    
    # Find all Markdown and PDF files (recursively)
    all_markdown_files = list(docs_folder.rglob("*.md"))
    pdf_files = list(docs_folder.rglob("*.pdf")) if PDF_AVAILABLE else []
    
    # Filter out INDEX.md files (case-insensitive)
    markdown_files = [
        f for f in all_markdown_files 
        if f.name.upper() != "INDEX.MD"
    ]
    skipped_index_files = len(all_markdown_files) - len(markdown_files)
    if skipped_index_files > 0:
        logger.info(f"Skipping {skipped_index_files} INDEX.md file(s)")
    
    if len(markdown_files) == 0 and len(pdf_files) == 0:
        logger.warning(f"No Markdown or PDF files found in {docs_folder}")
        return []
    
    logger.info(f"Found {len(markdown_files)} Markdown file(s) and {len(pdf_files)} PDF file(s) in {docs_folder}")
    
    # Process Markdown files (use markdown-specific chunking)
    for md_file in markdown_files:
        try:
            # Extract text and Source URL (get raw text for header splitting)
            raw_text, source_url = load_markdown(md_file, return_raw=True)

            # Get relative path for source file name (to include subdirectory info)
            try:
                rel_path = md_file.relative_to(docs_folder)
                source_file = safe_filename(str(rel_path).replace("/", "_"))
                file_path = str(rel_path)  # Keep original relative path with slashes
            except ValueError:
                source_file = safe_filename(md_file.name)
                file_path = md_file.name

            # Look up content hash from hash registry using source URL
            content_hash = None
            if hash_registry and source_url:
                content_hash = hash_registry.get_hash(source_url)
                if content_hash:
                    logger.debug(f"Found content hash for {source_url}: {content_hash[:16]}...")

            # Chunk the text (markdown-optimized chunking with Source URL)
            # Pass raw text so headers can be detected before cleaning
            file_chunks = chunk_text_markdown(
                text=raw_text,
                chunk_size=settings.CHUNK_SIZE,
                chunk_overlap=settings.CHUNK_OVERLAP,
                source_file=source_file,
                source_url=source_url,
                is_raw_text=True
            )

            # Add content_hash and file_path to all chunks from this file
            for chunk in file_chunks:
                chunk.content_hash = content_hash
                chunk.file_path = file_path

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
                file_path = str(rel_path)  # Keep original relative path with slashes
            except ValueError:
                source_file = safe_filename(pdf_file.name)
                file_path = pdf_file.name

            # Chunk the text (standard chunking for PDFs)
            file_chunks = chunk_text_pdf(
                text=text,
                chunk_size=settings.CHUNK_SIZE,
                chunk_overlap=settings.CHUNK_OVERLAP,
                source_file=source_file
            )

            # Add file_path to all chunks from this file (PDFs don't have content_hash)
            for chunk in file_chunks:
                chunk.file_path = file_path

            all_chunks.extend(file_chunks)
            logger.info(f"Created {len(file_chunks)} chunks from {pdf_file.name}")
            
        except Exception as e:
            logger.error(f"Error processing PDF file {pdf_file}: {e}")
            continue
    
    logger.info(f"Total chunks created: {len(all_chunks)}")
    return all_chunks
