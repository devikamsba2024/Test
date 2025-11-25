# WuChat RAG

A secure, production-ready RAG (Retrieval-Augmented Generation) application for document question answering.

## Features

- 📄 **PDF Document Processing**: Load and chunk PDF documents from a configurable folder
- 🔍 **Semantic Search**: Uses sentence-transformers for local embeddings and Chroma for vector storage
- 🤖 **LLM Integration**: OpenRouter API integration with configurable models
- 🔒 **Security**: Implements OWASP Top 10 security practices including input validation, prompt injection protection, and safe error handling
- 🎨 **Streamlit UI**: Clean, user-friendly chat interface
- 🏗️ **Modular Architecture**: Well-structured Python package ready for extension

## Installation

1. **Clone or navigate to the project directory**

2. **Create a virtual environment** (recommended):
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Set up environment variables**:
```bash
cp .env.example .env
# Edit .env and add your OPENROUTER_API_KEY
```

## Configuration

All configuration is done via environment variables (see `.env.example`). Key settings:

- `OPENROUTER_API_KEY`: **Required** - Get from https://openrouter.ai/keys
- `WUCHAT_DOCS_ROOT`: Path to folder containing PDF documents (default: `/data/wuchat_docs`)
- `OPENROUTER_MODEL`: Model to use (default: `openai/gpt-4o-mini`)
- `WUCHAT_EMBEDDING_MODEL`: Embedding model (default: `sentence-transformers/all-MiniLM-L6-v2`)
- `WUCHAT_LLM_PROVIDER`: `openrouter` (default) or `vllm` for local LLMs
- `LOCAL_LLM_BASE_URL`: Base URL for your vLLM/OpenAI-compatible server (default: `http://localhost:8000/v1`)
- `LOCAL_LLM_MODEL`: Local model name exposed by your vLLM server

## Usage

### 1. Prepare Documents

Place your PDF files in the documents folder (default: `~/Documents/wuchat_docs`):

```bash
mkdir -p ~/Documents/wuchat_docs
cp your_documents.pdf ~/Documents/wuchat_docs/
```

You can customize this location by setting `WUCHAT_DOCS_ROOT` in your `.env` file.

### 2. Run Streamlit UI

```bash
streamlit run app_streamlit.py
```

The UI will open at `http://localhost:8501`.

### 3. Initialize Index

1. Click "🔨 Rebuild Index" in the sidebar
2. Wait for indexing to complete
3. Start asking questions!

### Using the Python API

```python
from wuchat_rag.api import initialize_index, answer_question, get_index_status

# Initialize index
result = initialize_index(force_rebuild=True)
print(result["status"])

# Answer a question
response = answer_question("What is the refund policy?")
print(response["answer"])
for source in response["sources"]:
    print(f"- {source['source_file']}")

# Check status
status = get_index_status()
print(f"Indexed chunks: {status['num_chunks']}")
```

## Architecture

```
wuchat_rag/
├── config.py          # Centralized configuration
├── security.py        # Input validation, sanitization, prompt injection guards
├── ingest.py          # PDF loading and chunking
├── vectorstore.py     # Chroma vector store and embeddings
├── llm_client.py      # OpenRouter API wrapper
├── rag_pipeline.py    # End-to-end RAG logic
└── api.py             # Clean API functions for external access

app_streamlit.py       # Streamlit UI (only uses api.py)
```

## Security Features

- ✅ **Input Validation**: All user inputs are validated and sanitized
- ✅ **Path Traversal Prevention**: Only allows access to configured document folder
- ✅ **Prompt Injection Protection**: Detects and mitigates injection attempts
- ✅ **Hardened System Prompts**: LLM instructed to use only retrieved context
- ✅ **Safe Error Handling**: Technical details logged, user-friendly messages shown
- ✅ **Secrets Management**: API keys loaded from environment variables
- ✅ **Resource Limits**: Max query length, chunk size, and timeout limits

## Future Enhancements

The codebase is designed for easy extension:

- **FastAPI Backend**: API functions in `api.py` can be wrapped with FastAPI endpoints
- **Authentication**: Comments indicate where JWT/API key auth should be added
- **Additional Formats**: Markdown and plain text support can be added to `ingest.py`
- **Alternative Vector Stores**: Easy to swap Chroma for FAISS or other stores

## License

[Your License Here]

## Contributing

[Your Contributing Guidelines Here]

