# FastAPI Backend Server

This document explains how to run the FastAPI backend server with CORS support for frontend integration.

## Overview

The FastAPI server (`api_server.py`) provides REST API endpoints that wrap the `wuchat_rag.api` functions. It includes CORS middleware configured to allow requests from `http://localhost:3000` (and `http://127.0.0.1:3000`).

## Quick Start

### Option 1: Run Locally (Development)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set environment variables:**
   ```bash
   export OPENROUTER_API_KEY=your_api_key
   export WUCHAT_DOCS_ROOT=/path/to/your/documents
   ```

3. **Run the server:**
   ```bash
   # Using uvicorn directly
   uvicorn api_server:app --host 0.0.0.0 --port 8501 --reload

   # Or using Python
   python api_server.py
   ```

4. **The API will be available at:**
   - API: `http://localhost:8501`
   - Docs: `http://localhost:8501/docs` (Swagger UI)
   - ReDoc: `http://localhost:8501/redoc`

### Option 2: Run with Docker

1. **Modify `Dockerfile` CMD** (or create a separate Dockerfile for API):
   ```dockerfile
   # Replace the Streamlit CMD with:
   CMD ["uvicorn", "api_server:app", "--host", "0.0.0.0", "--port", "8501"]
   ```

2. **Or add a separate service in `docker-compose.yml`:**
   ```yaml
   services:
     wuchat-api:
       build:
         context: .
         dockerfile: Dockerfile
       container_name: wuchat-api
       ports:
         - "8501:8501"
       environment:
         - OPENROUTER_API_KEY=${OPENROUTER_API_KEY}
         # ... other env vars
       volumes:
         - ${DOCS_HOST_PATH:-~/Documents/wuchat_docs}:/app/data:ro
         - chroma_db_data:/app/chroma_db
       command: uvicorn api_server:app --host 0.0.0.0 --port 8501
   ```

## API Endpoints

### `POST /api/answer`

Answer a question using the RAG pipeline.

**Request:**
```json
{
  "query": "What programs does WSU offer?"
}
```

**Response:**
```json
{
  "answer": "Wichita State University offers...",
  "sources": [
    {
      "source_file": "Degree-Programs.md",
      "chunk_index": 0,
      "page_number": null,
      "similarity_score": 0.85,
      "text_snippet": "..."
    }
  ],
  "query": "What programs does WSU offer?",
  "num_chunks_retrieved": 5
}
```

### `GET /api/status`

Get the current status of the document index.

**Response:**
```json
{
  "status": "ready",
  "num_chunks": 1234,
  "docs_root": "/app/data"
}
```

### `POST /api/refresh`

Refresh the document index (adds new documents if found).

**Response:**
```json
{
  "status": "success",
  "message": "Index refreshed with 1234 document chunks"
}
```

### `POST /api/rebuild?force=true`

Rebuild the document index from scratch.

**Query Parameters:**
- `force` (boolean, optional): Force rebuild even if index exists. Default: `false`

**Response:**
```json
{
  "status": "success",
  "message": "Index rebuilt with 1234 document chunks"
}
```

### `GET /health`

Health check endpoint.

**Response:**
```json
{
  "status": "healthy"
}
```

## CORS Configuration

The server is configured to allow requests from:
- `http://localhost:3000` (React/Next.js default)
- `http://127.0.0.1:3000` (Alternative localhost)

To add production origins, edit `api_server.py`:

```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "https://your-production-domain.com",  # Add here
    ],
    # ...
)
```

## Frontend Integration Example

### JavaScript/TypeScript (Fetch API)

```javascript
// Answer a question
const response = await fetch('http://localhost:8501/api/answer', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify({
    query: 'What programs does WSU offer?'
  })
});

const data = await response.json();
console.log(data.answer);
```

### React Example

```tsx
import { useState } from 'react';

function ChatComponent() {
  const [query, setQuery] = useState('');
  const [answer, setAnswer] = useState('');

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    
    const response = await fetch('http://localhost:8501/api/answer', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query }),
    });
    
    const data = await response.json();
    setAnswer(data.answer);
  };

  return (
    <form onSubmit={handleSubmit}>
      <input
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        placeholder="Ask a question..."
      />
      <button type="submit">Ask</button>
      {answer && <div>{answer}</div>}
    </form>
  );
}
```

## Running Both Streamlit and FastAPI

If you want to run both the Streamlit UI and FastAPI backend:

1. **Streamlit (port 8501):**
   ```bash
   streamlit run app_streamlit.py --server.port=8501
   ```

2. **FastAPI (port 8502):**
   ```bash
   uvicorn api_server:app --host 0.0.0.0 --port 8502 --reload
   ```

Then configure your frontend to use `http://localhost:8502` for API calls.

## Security Notes

⚠️ **For Production:**

1. **Add Authentication:** The current implementation has no authentication. Add API key or JWT authentication before deploying.

2. **Rate Limiting:** Consider adding rate limiting middleware to prevent abuse.

3. **HTTPS:** Always use HTTPS in production. Configure a reverse proxy (nginx, Caddy) with SSL certificates.

4. **CORS Origins:** Restrict CORS origins to your actual frontend domain(s) in production.

5. **Input Validation:** The underlying `wuchat_rag.api` functions already handle validation, but you may want additional middleware for defense in depth.

## LLM Connection Retry Logic

The LLM client implements automatic retry logic to handle connection failures and transient errors.

### Connection Errors (ConnectionError, Timeout)

For connection errors, the system performs **3 retries** (4 total attempts: 1 initial + 3 retries) with exponential backoff:

- **Attempt 1:** Immediate (initial request)
- **Attempt 2:** Wait 1 second, then retry
- **Attempt 3:** Wait 2 seconds, then retry
- **Attempt 4:** Wait 4 seconds, then retry

**Total maximum wait time:** ~7 seconds (1 + 2 + 4 seconds)

### HTTP Status Code Errors (429, 500, 502, 503, 504)

For HTTP status code errors, the system performs **3 retries** via urllib3 retry strategy:

- Retries on status codes: `429` (Too Many Requests), `500` (Internal Server Error), `502` (Bad Gateway), `503` (Service Unavailable), `504` (Gateway Timeout)
- Backoff delays: 1, 2, 4 seconds between retries

### Implementation Details

The retry logic is implemented in `wuchat_rag/llm_client.py`:

1. **Manual retry loop** handles `ConnectionError` and `Timeout` exceptions (lines 182-224)
2. **urllib3 retry strategy** handles HTTP status code errors (lines 101-109)

This dual approach ensures robust handling of both network-level connection issues and application-level HTTP errors.

### Logging

When retries occur, you'll see warning logs like:
```
Connection attempt 1 failed: [error]. Retrying in 1 seconds...
Connection attempt 2 failed: [error]. Retrying in 2 seconds...
```

## Troubleshooting

### CORS Errors

If you see CORS errors in the browser console:

1. **Check the origin:** Ensure your frontend is running on `http://localhost:3000` (or update CORS config).

2. **Check headers:** The server allows all headers, but ensure your frontend sends `Content-Type: application/json` for POST requests.

3. **Check credentials:** If using cookies/auth headers, ensure `allow_credentials=True` is set (already configured).

### Port Already in Use

If port 8501 is already in use (e.g., by Streamlit):

```bash
# Use a different port
uvicorn api_server:app --host 0.0.0.0 --port 8502 --reload
```

Then update your frontend to use `http://localhost:8502`.

