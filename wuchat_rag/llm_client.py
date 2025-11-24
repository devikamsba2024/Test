"""LLM client wrapper for OpenRouter API.

Provides a clean interface for calling LLM APIs with proper error handling,
timeouts, and security considerations.
"""

import logging
from typing import Optional, Dict, Any
import time

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False
    requests = None  # type: ignore

from .config import settings
from .security import sanitize_for_logging

logger = logging.getLogger(__name__)


class OpenRouterClient:
    """Client for OpenRouter API."""
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: int = 30
    ):
        """Initialize OpenRouter client.
        
        Args:
            api_key: OpenRouter API key (defaults to settings.OPENROUTER_API_KEY)
            model: Model name (defaults to settings.OPENROUTER_MODEL)
            base_url: API base URL (defaults to settings.OPENROUTER_BASE_URL)
            timeout: Request timeout in seconds
            
        Raises:
            ValueError: If API key is not provided
        """
        if not REQUESTS_AVAILABLE:
            raise ImportError(
                "requests is required. Install with: pip install requests"
            )
        
        # Validate settings before using
        settings.validate()
        
        self.api_key = api_key or settings.OPENROUTER_API_KEY
        if not self.api_key:
            raise ValueError("OpenRouter API key is required")
        
        self.model = model or settings.OPENROUTER_MODEL
        self.base_url = (base_url or settings.OPENROUTER_BASE_URL).rstrip("/")
        self.timeout = timeout
        
        logger.info(f"Initialized OpenRouter client with model: {self.model}")
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Generate text completion using OpenRouter API.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            temperature: Sampling temperature (0-2)
            max_tokens: Maximum tokens to generate
            
        Returns:
            Generated text response
            
        Raises:
            ValueError: If request fails or returns invalid response
            TimeoutError: If request times out
            
        Security: Never logs full prompts or API keys. Validates inputs.
        """
        # Security: Validate input
        if not prompt or not isinstance(prompt, str):
            raise ValueError("Prompt must be a non-empty string")
        
        # Security: Limit prompt length (prevent abuse)
        max_prompt_len = 50000  # Reasonable limit
        if len(prompt) > max_prompt_len:
            logger.warning(f"Prompt length {len(prompt)} exceeds limit, truncating")
            prompt = prompt[:max_prompt_len]
        
        temperature = temperature if temperature is not None else settings.LLM_TEMPERATURE
        max_tokens = max_tokens if max_tokens is not None else settings.LLM_MAX_TOKENS
        
        # Prepare messages
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        # Prepare request payload
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        
        # Prepare headers
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/wuchat-rag",  # Optional: identify your app
            "X-Title": "WuChat RAG",  # Optional: identify your app
        }
        
        # Log request (without secrets)
        logger.debug(
            f"Calling OpenRouter API: model={self.model}, "
            f"prompt_length={len(prompt)}, "
            f"temperature={temperature}"
        )
        
        start_time = time.time()
        
        try:
            # Make API request
            response = requests.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=self.timeout
            )
            
            elapsed = time.time() - start_time
            
            # Check status code
            response.raise_for_status()
            
            # Parse response
            data = response.json()
            
            if "choices" not in data or not data["choices"]:
                logger.error(f"Invalid response format from OpenRouter: {sanitize_for_logging(str(data))}")
                raise ValueError("Invalid response from LLM API")
            
            result_text = data["choices"][0]["message"]["content"]
            
            # Log response (safe)
            logger.info(
                f"OpenRouter API call completed in {elapsed:.2f}s, "
                f"response_length={len(result_text)}"
            )
            
            return result_text.strip()
        
        except requests.exceptions.Timeout:
            logger.error(f"OpenRouter API request timed out after {self.timeout}s")
            raise TimeoutError(f"LLM request timed out after {self.timeout} seconds")
        
        except requests.exceptions.RequestException as e:
            logger.error(f"OpenRouter API request failed: {e}")
            # Security: Don't leak API errors with sensitive info to caller
            raise ValueError("Failed to generate response from LLM. Please try again.")
        
        except (KeyError, ValueError, IndexError) as e:
            logger.error(f"Error parsing OpenRouter response: {e}")
            raise ValueError("Invalid response format from LLM API")
        
        except Exception as e:
            logger.error(f"Unexpected error calling OpenRouter: {e}")
            raise ValueError("Unexpected error during LLM generation")


def get_llm_client() -> OpenRouterClient:
    """Get a configured LLM client instance.
    
    Returns:
        OpenRouterClient instance using settings from config
    """
    return OpenRouterClient(
        api_key=settings.OPENROUTER_API_KEY,
        model=settings.OPENROUTER_MODEL,
        base_url=settings.OPENROUTER_BASE_URL,
        timeout=settings.LLM_TIMEOUT_SECONDS
    )

