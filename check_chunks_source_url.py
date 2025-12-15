#!/usr/bin/env python3
"""Check if all chunks in the vector store have Source URLs."""

import sys
from pathlib import Path
from typing import Optional

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from wuchat_rag.config import settings
from wuchat_rag.vectorstore import ChromaVectorStore
import re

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

def main():
    """Check all chunks for Source URLs."""
    print("Initializing vector store...")
    vector_store = ChromaVectorStore(
        persist_directory=settings.CHROMA_PERSIST_DIR,
        collection_name="wuchat_docs"
    )
    
    collection = vector_store.collection
    total_chunks = collection.count()
    print(f"\nTotal chunks in vector store: {total_chunks}")
    
    if total_chunks == 0:
        print("No chunks found in vector store!")
        return
    
    # Get all chunks
    print("\nFetching all chunks...")
    all_results = collection.get(limit=total_chunks)
    
    if not all_results or not all_results.get("documents"):
        print("No documents found!")
        return
    
    documents = all_results["documents"]
    metadatas = all_results.get("metadatas", [])
    ids = all_results.get("ids", [])
    
    print(f"Retrieved {len(documents)} chunks\n")
    
    # Check each chunk
    chunks_with_url = 0
    chunks_without_url = 0
    source_files_without_url = set()
    
    for i, (doc_id, doc_text) in enumerate(zip(ids, documents)):
        source_url = extract_source_url(doc_text)
        metadata = metadatas[i] if i < len(metadatas) else {}
        source_file = metadata.get("source_file", "unknown")
        
        if source_url:
            chunks_with_url += 1
        else:
            chunks_without_url += 1
            source_files_without_url.add(source_file)
            if chunks_without_url <= 10:  # Show first 10 examples
                preview = doc_text[:100].replace('\n', ' ')
                print(f"  ✗ Chunk {i+1} ({source_file}): No Source URL")
                print(f"    Preview: {preview}...")
    
    print(f"\n{'='*60}")
    print(f"Summary:")
    print(f"  ✓ Chunks WITH Source URL: {chunks_with_url} ({chunks_with_url/total_chunks*100:.1f}%)")
    print(f"  ✗ Chunks WITHOUT Source URL: {chunks_without_url} ({chunks_without_url/total_chunks*100:.1f}%)")
    
    if source_files_without_url:
        print(f"\n  Files with chunks missing Source URLs:")
        for source_file in sorted(source_files_without_url):
            count = sum(1 for i, doc_text in enumerate(documents) 
                       if not extract_source_url(doc_text) and 
                       (metadatas[i] if i < len(metadatas) else {}).get("source_file") == source_file)
            print(f"    - {source_file}: {count} chunks")
    
    if chunks_without_url == 0:
        print("\n✓ All chunks have Source URLs!")
    else:
        print(f"\n⚠ Warning: {chunks_without_url} chunks are missing Source URLs")

if __name__ == "__main__":
    main()

