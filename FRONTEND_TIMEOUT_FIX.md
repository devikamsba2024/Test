# Frontend Timeout Fix

## Problem
The backend takes 15-20 seconds to process RAG requests, but the frontend is timing out before receiving the response, causing "signal is aborted" errors.

## Solution: Increase Frontend Timeout

### Option 1: Using Fetch API

```javascript
// Create an AbortController with a 60-second timeout
const controller = new AbortController();
const timeoutId = setTimeout(() => controller.abort(), 60000); // 60 seconds

try {
  const response = await fetch('http://localhost:8501/api/ask', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      q: question,
      user_id: userId,
      session_id: sessionId
    }),
    signal: controller.signal
  });
  
  clearTimeout(timeoutId); // Clear timeout if request completes
  
  if (!response.ok) {
    throw new Error(`HTTP error! status: ${response.status}`);
  }
  
  const data = await response.json();
  return data;
} catch (error) {
  clearTimeout(timeoutId);
  if (error.name === 'AbortError') {
    throw new Error('Request timed out. Please try again.');
  }
  throw error;
}
```

### Option 2: Using Axios

```javascript
import axios from 'axios';

const response = await axios.post('http://localhost:8501/api/ask', {
  q: question,
  user_id: userId,
  session_id: sessionId
}, {
  timeout: 60000, // 60 seconds
  headers: {
    'Content-Type': 'application/json'
  }
});

return response.data;
```

### Option 3: Using Next.js API Route (if applicable)

If you're using Next.js, you can increase the timeout in your API route:

```javascript
// In your Next.js API route
export const config = {
  api: {
    responseLimit: false,
    bodyParser: {
      sizeLimit: '1mb',
    },
  },
  maxDuration: 60, // 60 seconds (Next.js 13.4+)
}
```

## Backend Status

The backend is configured with:
- Keep-alive timeout: 75 seconds
- Request processing: 15-30 seconds typical
- CORS enabled for `http://localhost:3000`

## Testing

Test the backend directly:
```bash
curl -X POST http://localhost:8501/api/ask \
  -H "Content-Type: application/json" \
  -H "Origin: http://localhost:3000" \
  -d '{"q": "test question", "user_id": "test", "session_id": "test"}' \
  --max-time 90
```

This should return a response in ~18 seconds.

