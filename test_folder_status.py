#!/usr/bin/env python3
"""Test script to verify folder processing status logic."""

import sys
import os
from pathlib import Path

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from wuchat_rag.config import settings
from wuchat_rag.vectorstore import ChromaVectorStore
from wuchat_rag.security import safe_filename

def test_folder_status():
    """Test folder processing status calculation."""
    print("=" * 60)
    print("Testing Folder Processing Status")
    print("=" * 60)
    
    folder_status = {}
    
    try:
        # Get vector store
        print("\n1. Initializing vector store...")
        vector_store = ChromaVectorStore(
            persist_directory=str(settings.CHROMA_PERSIST_DIR),
            collection_name="wuchat_docs"
        )
        print("   ✓ Vector store initialized")
        
        # Get all indexed source files
        print("\n2. Getting indexed source files...")
        indexed_source_files = set()
        try:
            all_results = vector_store.collection.get()
            if all_results and "metadatas" in all_results:
                for metadata in all_results["metadatas"]:
                    if metadata and "source_file" in metadata:
                        indexed_source_files.add(metadata["source_file"])
            print(f"   ✓ Found {len(indexed_source_files)} indexed source files")
        except Exception as e:
            print(f"   ⚠ Error getting indexed files: {e}")
        
        # Get all files from filesystem organized by folder
        print("\n3. Scanning filesystem for documents...")
        docs_root = Path(settings.DOCS_ROOT)
        if not docs_root.exists():
            print(f"   ⚠ Documents folder does not exist: {docs_root}")
            return folder_status
        
        print(f"   ✓ Documents folder: {docs_root}")
        
        # Organize files by folder
        folder_files = {}  # folder_path -> set of source_file names
        for file_path in docs_root.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in (".md", ".pdf"):
                try:
                    rel_path = file_path.relative_to(docs_root)
                    folder_path = str(rel_path.parent) if rel_path.parent != Path(".") else "root"
                    source_file = safe_filename(str(rel_path).replace("/", "_"))
                    
                    if folder_path not in folder_files:
                        folder_files[folder_path] = {"files": set(), "indexed": set()}
                    folder_files[folder_path]["files"].add(source_file)
                    
                    # Check if this file is indexed
                    if source_file in indexed_source_files:
                        folder_files[folder_path]["indexed"].add(source_file)
                except Exception as e:
                    print(f"   ⚠ Error processing file {file_path}: {e}")
        
        print(f"   ✓ Found {len(folder_files)} folders with documents")
        
        # Calculate status for each folder
        print("\n4. Calculating folder status...")
        for folder_path, data in folder_files.items():
            total_files = len(data["files"])
            indexed_files = len(data["indexed"])
            percentage = (indexed_files / total_files * 100) if total_files > 0 else 0
            
            folder_status[folder_path] = {
                "total": total_files,
                "indexed": indexed_files,
                "percentage": percentage,
                "status": "complete" if percentage == 100 else "incomplete"
            }
        
        print("   ✓ Status calculated for all folders")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return folder_status
    
    # Display results
    print("\n" + "=" * 60)
    print("Folder Processing Status Results")
    print("=" * 60)
    
    if folder_status:
        # Sort folders by name
        sorted_folders = sorted(folder_status.items(), key=lambda x: x[0])
        
        for folder_path, status in sorted_folders:
            folder_name = folder_path if folder_path != "root" else "Root"
            percentage = status["percentage"]
            indexed = status["indexed"]
            total = status["total"]
            
            if percentage == 100:
                print(f"✅ {folder_name}: {indexed}/{total} files ({percentage:.0f}% processed)")
            else:
                print(f"⚠️  {folder_name}: {indexed}/{total} files ({percentage:.0f}% processed)")
    else:
        print("No folders found or unable to get folder status.")
    
    print("\n" + "=" * 60)
    print("Test Complete!")
    print("=" * 60)
    
    return folder_status

if __name__ == "__main__":
    test_folder_status()

