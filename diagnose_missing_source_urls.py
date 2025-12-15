#!/usr/bin/env python3
"""Diagnose which files/chunks are missing Source URLs."""

import sys
from pathlib import Path
from typing import Optional
import re

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from wuchat_rag.config import settings
from wuchat_rag.vectorstore import ChromaVectorStore
from wuchat_rag.ingest import load_markdown, load_pdf, PDF_AVAILABLE

def extract_source_url(text: str) -> Optional[str]:
    """Extract source URL from chunk text."""
    if not text:
        return None
    source_pattern = r'Source:\s*(https?://[^\s\)]+|www\.[^\s\)]+)'
    source_match = re.search(source_pattern, text, re.IGNORECASE)
    if source_match:
        source_url = source_match.group(1)
        if source_url.startswith('www.'):
            source_url = 'https://' + source_url
        return source_url
    return None

def check_source_urls_in_files():
    """Check which source files have Source URLs."""
    print("Checking source files for Source URLs...")
    print("=" * 60)
    
    docs_folder = settings.DOCS_ROOT
    if not docs_folder.exists():
        print(f"ERROR: Documents folder does not exist: {docs_folder}")
        return
    
    markdown_files = list(docs_folder.rglob("*.md"))
    pdf_files = list(docs_folder.rglob("*.pdf")) if PDF_AVAILABLE else []
    
    print(f"\nFound {len(markdown_files)} markdown files and {len(pdf_files)} PDF files\n")
    
    files_without_url = []
    files_with_url = []
    
    # Check markdown files
    for md_file in markdown_files:
        try:
            _, source_url = load_markdown(md_file, return_raw=True)
            if source_url:
                files_with_url.append((md_file, source_url))
            else:
                files_without_url.append((md_file, None))
        except Exception as e:
            print(f"ERROR processing {md_file.name}: {e}")
            files_without_url.append((md_file, f"ERROR: {e}"))
    
    # PDFs don't have Source URLs (expected)
    for pdf_file in pdf_files:
        files_without_url.append((pdf_file, "PDF (no Source URL expected)"))
    
    print(f"Files WITH Source URL: {len(files_with_url)}")
    print(f"Files WITHOUT Source URL: {len(files_without_url)}")
    
    if files_without_url:
        print("\n" + "=" * 60)
        print("Files WITHOUT Source URLs:")
        print("-" * 60)
        for file_path, reason in files_without_url[:20]:  # Show first 20
            rel_path = file_path.relative_to(docs_folder) if docs_folder in file_path.parents else file_path.name
            print(f"  - {rel_path}")
            if reason and reason != "PDF (no Source URL expected)":
                print(f"    Reason: {reason}")
        if len(files_without_url) > 20:
            print(f"  ... and {len(files_without_url) - 20} more")
    
    return files_without_url

def check_chunks_in_vectorstore():
    """Check chunks in vector store for Source URLs."""
    print("\n" + "=" * 60)
    print("Checking chunks in vector store...")
    print("=" * 60)
    
    vector_store = ChromaVectorStore(
        persist_directory=settings.CHROMA_PERSIST_DIR,
        collection_name="wuchat_docs"
    )
    
    collection = vector_store.collection
    total_chunks = collection.count()
    print(f"\nTotal chunks: {total_chunks}")
    
    if total_chunks == 0:
        print("No chunks found in vector store!")
        return
    
    all_results = collection.get(limit=total_chunks)
    documents = all_results["documents"]
    metadatas = all_results.get("metadatas", [])
    
    chunks_without_url = []
    source_file_counts = {}
    
    for i, (doc_text, metadata) in enumerate(zip(documents, metadatas)):
        source_url = extract_source_url(doc_text)
        source_file = metadata.get("source_file", "unknown") if metadata else "unknown"
        
        if not source_url:
            chunks_without_url.append((source_file, i))
            source_file_counts[source_file] = source_file_counts.get(source_file, 0) + 1
    
    print(f"\nChunks WITH Source URL: {total_chunks - len(chunks_without_url)} ({100 * (total_chunks - len(chunks_without_url)) / total_chunks:.1f}%)")
    print(f"Chunks WITHOUT Source URL: {len(chunks_without_url)} ({100 * len(chunks_without_url) / total_chunks:.1f}%)")
    
    if source_file_counts:
        print("\n" + "=" * 60)
        print("Source files with chunks missing Source URLs:")
        print("-" * 60)
        for source_file, count in sorted(source_file_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"  - {source_file}: {count} chunks")

def main():
    """Run diagnostics."""
    print("=" * 60)
    print("Source URL Diagnostic Tool")
    print("=" * 60)
    
    # Check source files
    files_without_url = check_source_urls_in_files()
    
    # Check chunks in vector store
    check_chunks_in_vectorstore()
    
    print("\n" + "=" * 60)
    print("Recommendations:")
    print("-" * 60)
    if files_without_url:
        print("1. Check markdown files listed above - they may be missing Source URLs")
        print("2. Ensure Source URLs are in format: 'Source: https://...' or '**Source:** https://...'")
        print("3. PDFs don't have Source URLs (this is expected)")
    else:
        print("All markdown files have Source URLs!")
    print("4. Rebuild index after fixing Source URLs in markdown files")

if __name__ == "__main__":
    main()

