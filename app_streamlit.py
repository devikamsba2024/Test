"""Streamlit UI for WuChat RAG application.

Provides a clean chat interface that only interacts with wuchat_rag.api
and never directly accesses low-level components.
"""

import streamlit as st
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Check Streamlit version for chat components
try:
    import streamlit as st
    streamlit_version = st.__version__
    version_parts = [int(x) for x in streamlit_version.split('.')]
    if version_parts < [1, 28, 0]:
        logger.warning(f"Streamlit version {streamlit_version} may not support chat components. Upgrade to 1.28.0+")
except Exception:
    pass

# Import API functions only
from wuchat_rag.api import (
    initialize_index,
    refresh_index,
    answer_question,
    get_index_status
)

# Page configuration
st.set_page_config(
    page_title="WuChat RAG",
    page_icon="🤖",
    layout="centered",  # Changed to centered for better chat interface
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .source-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        border-left: 4px solid #1f77b4;
    }
    .answer-box {
        background-color: #e8f4f8;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "index_initialized" not in st.session_state:
        st.session_state.index_initialized = False


def display_index_status():
    """Display current index status in sidebar."""
    with st.sidebar:
        st.header("📊 Index Status")
        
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


def main():
    """Main Streamlit application."""
    initialize_session_state()
    
    # Header
    st.markdown('<div class="main-header">🤖 WuChat RAG</div>', unsafe_allow_html=True)
    st.markdown("Ask questions about your documents using Retrieval-Augmented Generation.")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 Refresh Index", use_container_width=True):
                with st.spinner("Refreshing index..."):
                    result = refresh_index()
                    if result["status"] == "success":
                        st.success(result["message"])
                    else:
                        st.error(result["message"])
        
        with col2:
            if st.button("🔨 Rebuild Index", use_container_width=True):
                with st.spinner("Rebuilding index (this may take a while)..."):
                    result = initialize_index(force_rebuild=True)
                    if result["status"] == "success":
                        st.success(result["message"])
                        st.session_state.index_initialized = True
                    else:
                        st.error(result["message"])
        
        st.divider()
        
        display_index_status()
        
        st.divider()
        
        st.markdown("### ℹ️ About")
        st.markdown("""
        **WuChat RAG** uses RAG (Retrieval-Augmented Generation) to answer 
        questions about your documents.
        
        Place Markdown files in the configured documents folder, then initialize 
        the index to start asking questions.
        """)
    
    # Auto-index check on startup
    if "auto_index_checked" not in st.session_state:
        st.session_state.auto_index_checked = True
        try:
            # Trigger auto-indexing if documents exist
            status = get_index_status()
            if status["status"] == "empty":
                # Try to auto-index if documents folder has files
                logger.info("Index is empty, checking for documents to auto-index...")
                result = refresh_index()
                if result["status"] == "success" and "chunks" in result["message"].lower():
                    st.success("✅ Auto-indexed documents! Index is ready.")
                    st.rerun()  # Rerun to update the display
            else:
                # Check if new documents were added
                result = refresh_index()
                if "refreshed with" in result["message"].lower():
                    st.success(f"✅ {result['message']}")
                    st.rerun()
        except Exception as e:
            logger.error(f"Error during auto-index check: {e}")
    
    # Check index status
    try:
        status = get_index_status()
        if status["status"] == "empty":
            st.warning("⚠️ **No documents indexed yet.**")
            st.info("""
            1. Place Markdown files in your documents folder (`~/Documents/wuchat_docs/`)
            2. The index will auto-update when documents are detected
            3. Or click '🔨 Rebuild Index' in the sidebar to manually rebuild
            4. Start asking questions!
            """)
            # Don't stop, allow user to add documents and see them indexed
    except Exception as e:
        st.error(f"Failed to check index status: {e}")
    
    # Chat interface
    st.header("💬 Chat")
    
    # Display chat history using chat_message template
    if st.session_state.messages:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                
                # Show sources if available
                if message["role"] == "assistant" and "sources" in message:
                    with st.expander("📚 Sources", expanded=False):
                        for i, source in enumerate(message["sources"], 1):
                            st.markdown(f"""
                            <div class="source-card">
                                <strong>Source {i}:</strong> {source['source_file']}<br>
                                <small>Similarity: {source['similarity_score']:.3f}</small><br>
                                <small>Snippet: {source['text_snippet'][:150]}...</small>
                            </div>
                            """, unsafe_allow_html=True)
    else:
        # Welcome message when no chat history
        with st.chat_message("assistant"):
            st.markdown("👋 Welcome to WuChat RAG! Ask me anything about your documents.")
            st.info("💡 Type your question in the chat input box below.")
    
    # Chat input - this creates the chat input at the bottom of the page
    user_query = st.chat_input("Ask a question about your documents...")
    
    if user_query:
        # Security: Limit input length in UI (additional client-side check)
        max_length = 500
        if len(user_query) > max_length:
            st.error(f"Query too long. Maximum {max_length} characters.")
            st.stop()
        
        # Add user message to chat history and display it
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)
        
        # Generate answer with assistant message
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            with st.spinner("Thinking..."):
                try:
                    # Security: All validation happens in api.answer_question()
                    result = answer_question(user_query)
                    
                    answer = result["answer"]
                    sources = result["sources"]
                    
                    # Display answer in the chat message
                    message_placeholder.markdown(answer)
                    
                    # Display sources in expandable section
                    if sources:
                        with st.expander(f"📚 Sources ({len(sources)})", expanded=False):
                            for i, source in enumerate(sources, 1):
                                similarity = source.get("similarity_score", 0.0)
                                snippet = source.get("text_snippet", "")
                                
                                st.markdown(f"""
                                **Source {i}:** `{source['source_file']}`
                                - **Similarity:** {similarity:.3f}
                                - **Snippet:** {snippet[:200]}...
                                """)
                    
                    # Add assistant response to history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })
                
                except ValueError as e:
                    # User-friendly error message (don't leak internal details)
                    error_msg = str(e)
                    message_placeholder.error(f"❌ {error_msg}")
                    
                    # Log technical details (not shown to user)
                    logger.error(f"Error answering question: {e}", exc_info=True)
                
                except Exception as e:
                    # Generic error message (security: don't leak stack traces)
                    message_placeholder.error("❌ An error occurred while processing your question. Please try again.")
                    
                    # Log technical details (not shown to user)
                    logger.error(f"Unexpected error: {e}", exc_info=True)


if __name__ == "__main__":
    main()

