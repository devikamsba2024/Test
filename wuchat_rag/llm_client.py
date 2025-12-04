"""LLM client wrapper supporting OpenRouter and local vLLM endpoints.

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


class LLMClient:
    """Generic LLM client with support for OpenRouter and local vLLM endpoints."""
    
    def __init__(
        self,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: int = 30
    ):
        """Initialize LLM client.
        
        Args:
            provider: LLM provider ("openrouter" or "vllm")
            api_key: API key if required (defaults based on provider)
            model: Model name (defaults based on provider)
            base_url: API base URL (defaults based on provider)
            timeout: Request timeout in seconds
            
        Raises:
            ValueError: If configuration is invalid
        """
        if not REQUESTS_AVAILABLE:
            raise ImportError(
                "requests is required. Install with: pip install requests"
            )
        
        # Normalize provider
        self.provider = (provider or settings.LLM_PROVIDER).lower()
        logger.debug(f"Initializing LLM client with provider: {self.provider}")
        
        # Validate settings according to provider
        try:
            settings.validate()
            logger.debug("Settings validation passed")
        except ValueError as e:
            logger.error(f"Configuration validation failed: {e}")
            raise
        
        if self.provider == "openrouter":
            self.api_key = api_key or settings.OPENROUTER_API_KEY
            if not self.api_key:
                raise ValueError("OpenRouter API key is required")
            self.model = model or settings.OPENROUTER_MODEL
            self.base_url = (base_url or settings.OPENROUTER_BASE_URL).rstrip("/")
            self.headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/wuchat-rag",
                "X-Title": "WuChat RAG",
            }
        elif self.provider == "vllm":
            self.api_key = api_key or settings.LOCAL_LLM_API_KEY
            self.model = model or settings.LOCAL_LLM_MODEL
            self.base_url = (base_url or settings.LOCAL_LLM_BASE_URL).rstrip("/")
            self.headers = {
                "Content-Type": "application/json"
            }
            if self.api_key:
                self.headers["Authorization"] = f"Bearer {self.api_key}"
        else:
            raise ValueError(
                f"Unsupported LLM provider '{self.provider}'. "
                "Supported providers: openrouter, vllm."
            )
        
        self.timeout = timeout
        
        logger.info(
            f"Initialized LLM client with provider={self.provider}, model={self.model}, base_url={self.base_url}"
        )
        logger.debug(f"LLM client headers: {dict(self.headers)}")
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Generate text completion using configured LLM provider.
        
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
        
        # Log request (without secrets)
        logger.debug(
            f"Calling LLM provider '{self.provider}': model={self.model}, "
            f"prompt_length={len(prompt)}, "
            f"temperature={temperature}"
        )
        
        start_time = time.time()
        
        try:
            # Make API request
            endpoint = f"{self.base_url}/chat/completions"
            logger.debug(f"Making request to endpoint: {endpoint}")
            logger.debug(f"Request headers: {dict(self.headers)}")
            logger.debug(f"Request payload keys: {list(payload.keys())}")
            
            response = requests.post(
                endpoint,
                json=payload,
                headers=self.headers,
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
            logger.error(f"LLM request timed out after {self.timeout}s")
            raise TimeoutError(f"LLM request timed out after {self.timeout} seconds")
        
        except requests.exceptions.ConnectionError as e:
            logger.error(f"LLM API connection failed: {e}")
            logger.error(f"Failed to connect to: {endpoint}")
            logger.error(f"Base URL: {self.base_url}")
            logger.error(f"Provider: {self.provider}")
            raise ValueError(f"Failed to connect to LLM server at {self.base_url}. Please check if the server is running and accessible.")
        
        except requests.exceptions.RequestException as e:
            logger.error(f"LLM API request failed: {e}")
            logger.error(f"Request endpoint: {endpoint}")
            # Security: Don't leak API errors with sensitive info to caller
            raise ValueError("Failed to generate response from LLM. Please try again.")
        
        except (KeyError, ValueError, IndexError) as e:
            logger.error(f"Error parsing LLM response: {e}")
            raise ValueError("Invalid response format from LLM API")
        
        except Exception as e:
            logger.error(f"Unexpected error during LLM generation: {e}")
            raise ValueError("Unexpected error during LLM generation")


def get_llm_client() -> LLMClient:
    """Get a configured LLM client instance based on settings.
    
    Returns:
        LLMClient instance using settings from config
    """
    return LLMClient(
        provider=settings.LLM_PROVIDER,
        timeout=settings.LLM_TIMEOUT_SECONDS
    )

