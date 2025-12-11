"""Streamlit UI for WuChat RAG application.

Provides a dashboard interface for monitoring and managing the RAG index.
"""

import logging
import os
import sys
import streamlit as st
import requests

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Check Streamlit version for chat components
try:
    import streamlit
    streamlit_version = streamlit.__version__
    if streamlit_version < "1.28.0":
        logger.warning(f"Streamlit version {streamlit_version} may not support chat components. Upgrade to 1.28.0+")
except ImportError:
    logger.warning("Could not determine Streamlit version")

from wuchat_rag.api import (
    get_index_status,
    initialize_index,
    refresh_index,
)
from wuchat_rag.config import settings
from wuchat_rag.vectorstore import ChromaVectorStore

# Page configuration
st.set_page_config(
    page_title="WuChat RAG",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        padding: 1rem 0;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .source-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize session state variables."""
    if "index_initialized" not in st.session_state:
        st.session_state.index_initialized = False


def get_folder_processing_status():
    """Get processing status for each folder."""
    from wuchat_rag.vectorstore import ChromaVectorStore
    from wuchat_rag.security import safe_filename
    from pathlib import Path
    
    folder_status = {}
    
    try:
        # Get vector store
        vector_store = ChromaVectorStore(
            persist_directory=str(settings.CHROMA_PERSIST_DIR),
            collection_name="wuchat_docs"
        )
        
        # Get all indexed source files
        indexed_source_files = set()
        try:
            all_results = vector_store.collection.get()
            if all_results and "metadatas" in all_results:
                for metadata in all_results["metadatas"]:
                    if metadata and "source_file" in metadata:
                        indexed_source_files.add(metadata["source_file"])
        except Exception as e:
            logger.debug(f"Could not get indexed files: {e}")
        
        # Get all files from filesystem organized by folder
        docs_root = Path(settings.DOCS_ROOT)
        if not docs_root.exists():
            return folder_status
        
        # Organize files by folder (handles nested folders)
        folder_files = {}  # folder_path -> {files: set, indexed: set}
        
        for file_path in docs_root.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() == ".md":
                try:
                    rel_path = file_path.relative_to(docs_root)
                    source_file = safe_filename(str(rel_path).replace("/", "_"))
                    
                    # Get folder path - handle nested folders properly
                    # rel_path.parent gives the folder path relative to docs_root
                    if rel_path.parent == Path("."):
                        folder_path = "root"
                    else:
                        # Use the full folder path as string (e.g., "folder1/subfolder1")
                        folder_path = str(rel_path.parent).replace("\\", "/")  # Normalize path separators
                    
                    if folder_path not in folder_files:
                        folder_files[folder_path] = {"files": set(), "indexed": set()}
                    folder_files[folder_path]["files"].add(source_file)
                    
                    # Check if this file is indexed
                    if source_file in indexed_source_files:
                        folder_files[folder_path]["indexed"].add(source_file)
                except Exception as e:
                    logger.debug(f"Error processing file {file_path}: {e}")
        
        # Calculate status for each folder (including nested folders)
        for folder_path, data in folder_files.items():
            total_files = len(data["files"])
            indexed_files = len(data["indexed"])
            percentage = (indexed_files / total_files * 100) if total_files > 0 else 0
            
            # Get lists of indexed and missing files
            indexed_file_list = sorted(list(data["indexed"]))
            missing_file_list = sorted(list(data["files"] - data["indexed"]))
            
            # Determine folder depth for display (count path separators)
            depth = folder_path.count("/") if folder_path != "root" else 0
            
            folder_status[folder_path] = {
                "total": total_files,
                "indexed": indexed_files,
                "percentage": percentage,
                "status": "complete" if percentage == 100 else "incomplete",
                "indexed_files": indexed_file_list,
                "missing_files": missing_file_list,
                "depth": depth,
                "path": folder_path
            }
    
    except Exception as e:
        logger.error(f"Error getting folder status: {e}")
        import traceback
        logger.error(traceback.format_exc())
    
    return folder_status
    return folder_status


def get_dashboard_stats():
    """Get comprehensive dashboard statistics."""
    from wuchat_rag.vectorstore import ChromaVectorStore
    
    stats = {
        "chunks_in_vector_db": 0,
        "documents_in_vector_db": 0,
        "documents_in_repo": 0,
    }
    
    try:
        # Get chunks count from vector store
        vector_store = ChromaVectorStore(
            persist_directory=str(settings.CHROMA_PERSIST_DIR),
            collection_name="wuchat_docs"
        )
        chunks_count = vector_store.count()
        stats["chunks_in_vector_db"] = chunks_count
        
        # Get unique documents from vector store
        try:
            all_results = vector_store.collection.get()
            if all_results and "metadatas" in all_results:
                unique_docs = set()
                for metadata in all_results["metadatas"]:
                    if metadata and "source_file" in metadata:
                        unique_docs.add(metadata["source_file"])
                stats["documents_in_vector_db"] = len(unique_docs)
        except Exception as e:
            logger.debug(f"Could not get unique documents: {e}")
        
        # Count documents in repository
        docs_root = settings.DOCS_ROOT
        if os.path.exists(docs_root):
            doc_files = []
            for root, dirs, files in os.walk(docs_root):
                for file in files:
                    if file.endswith(".md"):
                        doc_files.append(os.path.join(root, file))
            stats["documents_in_repo"] = len(doc_files)
    except Exception as e:
        logger.error(f"Error getting dashboard stats: {e}")
    
    return stats


def display_index_status():
    """Display current index status in sidebar."""
    st.subheader("📊 Index Status")
    
    # Check for ongoing index operations
    try:
        response = requests.get("http://localhost:8501/api/index-operation-status", timeout=2)
        if response.status_code == 200:
            op_status = response.json()
            if op_status.get("in_progress", False):
                st.warning("⏳ Index operation in progress...")
                op_type = op_status.get("operation_type", "unknown")
                progress_msg = op_status.get("progress_message", "")
                elapsed_sec = op_status.get("elapsed_seconds")
                
                st.info(f"**Type:** {op_type}")
                if progress_msg:
                    st.caption(f"**Status:** {progress_msg}")
                if elapsed_sec is not None:
                    if elapsed_sec >= 60:
                        elapsed_min = elapsed_sec // 60
                        elapsed_remainder = elapsed_sec % 60
                        elapsed_str = f"{elapsed_min}m {elapsed_remainder}s"
                    else:
                        elapsed_str = f"{elapsed_sec}s"
                    st.caption(f"⏱️ Elapsed: {elapsed_str}")
                st.divider()
    except Exception as e:
        logger.debug(f"Could not get operation status: {e}")
        
        try:
            status = get_index_status()
            
            if status["status"] == "error":
                st.error("Error loading index status")
                st.code(status.get("error", "Unknown error"))
            elif status["status"] == "empty":
                st.warning("⚠️ No documents indexed")
                st.info("Click 'Initialize/Rebuild Index' to load documents.")
            else:
                st.success(f"✅ Index ready")
                st.metric("Document Chunks", status["num_chunks"])
                st.caption(f"Docs folder: `{status['docs_root']}`")
            
        except Exception as e:
            st.error(f"Failed to get index status: {e}")


def display_dashboard():
    """Display comprehensive dashboard with statistics."""
    st.header("📊 Dashboard")
    
    # Index Management Section
    st.subheader("⚙️ Index Management")
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🔄 Refresh Index", use_container_width=True, type="primary"):
            with st.spinner("Refreshing index..."):
                try:
                    result = refresh_index()
                    if result["status"] == "success":
                        st.success(result["message"])
                        st.rerun()
                    else:
                        st.error(result["message"])
                except Exception as e:
                    st.error(f"Error: {e}")
    
    with col2:
        if st.button("🔨 Rebuild Index", use_container_width=True):
            with st.spinner("Rebuilding index (this may take a while)..."):
                try:
                    result = initialize_index(force_rebuild=True)
                    if result["status"] == "success":
                        st.success(result["message"])
                        st.session_state.index_initialized = True
                        st.rerun()
                    else:
                        st.error(result["message"])
                except Exception as e:
                    st.error(f"Error: {e}")
    
    st.divider()
    
    # Get statistics
    stats = get_dashboard_stats()
    
    # Create columns for metrics
    st.subheader("📈 Statistics")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            "Chunks in Vector DB",
            f"{stats['chunks_in_vector_db']:,}",
            help="Total number of document chunks indexed in ChromaDB"
        )
    
    with col2:
        st.metric(
            "Documents in Vector DB",
            f"{stats['documents_in_vector_db']:,}",
            help="Number of unique documents indexed"
        )
    
    with col3:
        st.metric(
            "Documents in Repository",
            f"{stats['documents_in_repo']:,}",
            help="Total number of documents in the repository"
        )
    
    st.divider()
    
    # Folder Processing Status
    st.subheader("📁 Folder Processing Status")
    
    with st.spinner("Loading folder status..."):
        folder_status = get_folder_processing_status()
    
    if folder_status:
        # Sort folders by path depth and name to show hierarchy
        # Root folders first, then nested folders
        sorted_folders = sorted(
            folder_status.items(), 
            key=lambda x: (x[1].get("depth", 0), x[0])
        )
        
        # Display folders with proper indentation for nested structure
        for folder_path, status in sorted_folders:
            # For nested folders, show full path or just folder name
            if folder_path == "root":
                folder_name = "Root"
                folder_display_name = "Root"
            else:
                # Show full path for nested folders to make hierarchy clear
                folder_display_name = folder_path
                # Also show just the folder name (last part)
                folder_name = folder_path.split("/")[-1]
            
            percentage = status["percentage"]
            indexed = status["indexed"]
            total = status["total"]
            indexed_files = status.get("indexed_files", [])
            missing_files = status.get("missing_files", [])
            depth = status.get("depth", 0)
            
            # Add indentation for nested folders
            indent = "  " * depth  # 2 spaces per level
            folder_display = f"{indent}📁 {folder_display_name}" if depth > 0 else f"📁 {folder_display_name}"
            
            # Create progress bar
            col1, col2 = st.columns([3, 1])
            with col1:
                if percentage == 100:
                    st.success(f"✅ **{folder_display}**: {indexed}/{total} files ({percentage:.0f}% processed)")
                else:
                    st.warning(f"⚠️ **{folder_display}**: {indexed}/{total} files ({percentage:.0f}% processed)")
                st.progress(percentage / 100)
            with col2:
                st.metric("Progress", f"{percentage:.0f}%", label_visibility="collapsed")
            
            # Show file details in expandable section
            with st.expander(f"{indent}  📄 View files in **{folder_display_name}**"):
                if indexed_files:
                    st.markdown(f"**✅ Processed files ({len(indexed_files)}):**")
                    # Display in columns for better layout
                    cols = st.columns(min(3, len(indexed_files)))
                    for file_idx, file_name in enumerate(indexed_files):
                        with cols[file_idx % len(cols)]:
                            st.markdown(f"✅ {file_name}")
                
                if missing_files:
                    st.markdown(f"**❌ Not processed ({len(missing_files)}):**")
                    # Display in columns for better layout
                    cols = st.columns(min(3, len(missing_files)))
                    for file_idx, file_name in enumerate(missing_files):
                        with cols[file_idx % len(cols)]:
                            st.markdown(f"❌ {file_name}")
                
                if not indexed_files and not missing_files:
                    st.info("No files found in this folder.")
    else:
        st.info("No folders found or unable to get folder status.")
    
    # Auto-refresh status and toggle
    st.divider()
    st.subheader("🔄 Auto-Refresh")
    
    try:
        response = requests.get("http://localhost:8501/api/auto-refresh/status", timeout=2)
        if response.status_code == 200:
            auto_refresh_data = response.json()
            current_status = auto_refresh_data.get("enabled", False)
            current_interval = auto_refresh_data.get("interval_seconds", 30)
            
            col1, col2 = st.columns([2, 1])
            with col1:
                auto_refresh_status = "✅ Enabled" if current_status else "❌ Disabled"
                st.markdown(f"**Status:** {auto_refresh_status}")
                if current_status:
                    interval_min = current_interval // 60
                    interval_sec = current_interval % 60
                    if interval_min > 0:
                        interval_str = f"{interval_min}m {interval_sec}s" if interval_sec > 0 else f"{interval_min}m"
                    else:
                        interval_str = f"{interval_sec}s"
                    st.caption(f"Checking for changes every {interval_str}")
            
            with col2:
                new_status = not current_status
                button_label = "Disable" if current_status else "Enable"
                
                if st.button(f"{button_label} Auto-Refresh", use_container_width=True):
                    try:
                        toggle_response = requests.post(
                            f"http://localhost:8501/api/auto-refresh/toggle?enabled={new_status}",
                            timeout=5
                        )
                        if toggle_response.status_code == 200:
                            st.success(f"Auto-refresh {'enabled' if new_status else 'disabled'}")
                            st.rerun()
                        else:
                            st.error("Failed to toggle auto-refresh")
                    except Exception as e:
                        st.error(f"Error toggling auto-refresh: {e}")
            
            # Interval configuration
            st.markdown("**Configure Refresh Interval:**")
            col1, col2 = st.columns([3, 1])
            with col1:
                new_interval = st.number_input(
                    "Interval (seconds)",
                    min_value=10,
                    max_value=3600,
                    value=current_interval,
                    step=10,
                    help="How often to check for document changes (10-3600 seconds)",
                    key="dashboard_auto_refresh_interval"
                )
            with col2:
                st.write("")  # Spacing
                st.write("")  # Spacing
                if st.button("Update Interval", use_container_width=True):
                    try:
                        interval_response = requests.post(
                            f"http://localhost:8501/api/auto-refresh/interval?interval={int(new_interval)}",
                            timeout=5
                        )
                        if interval_response.status_code == 200:
                            result = interval_response.json()
                            if result.get("status") == "success":
                                st.success(f"Interval set to {new_interval} seconds")
                                st.rerun()
                            else:
                                st.error(result.get("message", "Failed to set interval"))
                        else:
                            st.error("Failed to set interval")
                    except Exception as e:
                        st.error(f"Error setting interval: {e}")
        else:
            st.info("Auto-refresh status unavailable")
    except Exception as e:
        st.info("Auto-refresh control unavailable")
        logger.debug(f"Could not get auto-refresh status: {e}")


def main():
    """Main Streamlit application."""
    initialize_session_state()
    
    # Header
    st.markdown('<div class="main-header">🤖 WuChat RAG Dashboard</div>', unsafe_allow_html=True)
    
    # Sidebar with index status
    with st.sidebar:
        display_index_status()
    
    # Show Dashboard page
    display_dashboard()


if __name__ == "__main__":
    main()
