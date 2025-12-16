"""LLM client wrapper supporting OpenRouter and local vLLM endpoints.

Provides a clean interface for calling LLM APIs with proper error handling,
timeouts, and security considerations.
"""

import logging
from typing import Optional, Dict, Any, List
import time

try:
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False
    requests = None  # type: ignore
    HTTPAdapter = None  # type: ignore
    Retry = None  # type: ignore

from .config import settings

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
        
        # Create a session with retry logic for better reliability
        self.session = requests.Session()
        
        # Configure retry strategy
        # Note: urllib3 retries don't cover connection errors, so we'll handle those manually
        retry_strategy = Retry(
            total=3,  # Total number of retries
            backoff_factor=1,  # Wait 1, 2, 4 seconds between retries
            status_forcelist=[429, 500, 502, 503, 504],  # Retry on these status codes
            allowed_methods=["POST"],  # Only retry POST requests
            raise_on_status=False,  # Don't raise on status, let us handle it
            connect=3,  # Retry on connection errors (but this may not work for all cases)
            read=3  # Retry on read errors
        )
        
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        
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
        messages: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """Generate text completion using configured LLM provider.
        
        Args:
            prompt: User prompt (used if messages is None)
            system_prompt: Optional system prompt
            temperature: Sampling temperature (0-2)
            max_tokens: Maximum tokens to generate
            messages: Optional messages array (OpenWebUI style) - if provided, prompt is ignored
            
        Returns:
            Generated text response
            
        Raises:
            ValueError: If request fails or returns invalid response
            TimeoutError: If request times out
            
        Security: Never logs full prompts or API keys. Validates inputs.
        """
        temperature = temperature if temperature is not None else settings.LLM_TEMPERATURE
        max_tokens = max_tokens if max_tokens is not None else settings.LLM_MAX_TOKENS
        
        # Prepare messages - OpenWebUI style: use messages array if provided
        if messages:
            # Use provided messages array (full conversation history)
            # Add system prompt if provided
            if system_prompt:
                # Check if system message already exists
                if not messages or messages[0].get("role") != "system":
                    messages = [{"role": "system", "content": system_prompt}] + messages
                else:
                    # Update existing system message
                    messages[0]["content"] = system_prompt + "\n\n" + messages[0].get("content", "")
        else:
            # Legacy mode: use prompt string
            # Security: Validate input
            if not prompt or not isinstance(prompt, str):
                raise ValueError("Prompt must be a non-empty string")
            
            # Security: Limit prompt length (prevent abuse)
            if len(prompt) > settings.MAX_PROMPT_LENGTH:
                logger.warning(f"Prompt length {len(prompt)} exceeds limit, truncating")
                prompt = prompt[:settings.MAX_PROMPT_LENGTH]
            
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
            # Manual retry loop for connection errors (urllib3 retries don't always catch these)
            max_retries = settings.LLM_MAX_RETRIES
            retry_delay = settings.LLM_RETRY_DELAY_INITIAL
            endpoint = f"{self.base_url}/chat/completions"
            response = None
            last_exception = None
            
            for attempt in range(max_retries):
                try:
                    if attempt > 0:
                        logger.debug(f"Retry attempt {attempt + 1}/{max_retries} for endpoint: {endpoint}")
                    else:
                        logger.debug(f"Making request to endpoint: {endpoint}")
                    
                    # Use session for connection pooling and retries
                    response = self.session.post(
                        endpoint,
                        json=payload,
                        headers=self.headers,
                        timeout=self.timeout
                    )
                    
                    # If we got a response, break out of retry loop
                    break
                    
                except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
                    last_exception = e
                    # Close the connection to force a fresh connection on retry
                    if hasattr(self.session, 'close'):
                        try:
                            self.session.close()
                        except Exception:
                            pass
                    
                    if attempt < max_retries - 1:
                        logger.warning(
                            f"Connection attempt {attempt + 1} failed: {e}. "
                            f"Retrying in {retry_delay} seconds..."
                        )
                        time.sleep(retry_delay)
                        retry_delay *= 2  # Exponential backoff: 1s, 2s, 4s
                    else:
                        # Last attempt failed, will be handled below
                        pass
            
            # If all retries failed, raise the last exception
            if response is None and last_exception is not None:
                raise last_exception
            
            elapsed = time.time() - start_time
            
            # Check status code
            response.raise_for_status()
            
            # Parse response
            data = response.json()
            
            if "choices" not in data or not data["choices"]:
                logger.error(f"Invalid response format from LLM API: {str(data)}")
                raise ValueError("Invalid response from LLM API")
            
            # Extract content from response
            choice = data["choices"][0]
            
            if "message" not in choice:
                logger.error(f"Response missing 'message' field: {str(choice)}")
                raise ValueError("Invalid response format: missing 'message' field")
            
            message = choice["message"]
            
            # Some models (like GPT-OSS-20B) return text in reasoning_content instead of content
            result_text = message.get("content")
            
            # Fallback to reasoning_content if content is None (for models like GPT-OSS-20B)
            if result_text is None:
                result_text = message.get("reasoning_content")
                if result_text is not None:
                    logger.debug("Using reasoning_content as content is None (GPT-OSS-20B model behavior)")
            
            # Validate that we have actual text content
            if result_text is None or not isinstance(result_text, str):
                logger.error(f"Response 'content' and 'reasoning_content' are both None or invalid. Full message: {str(message)}")
                logger.error(f"Full response: {str(data)}")
                raise ValueError("LLM API returned empty or invalid content. The model may have refused to answer or returned an error.")
            
            # Ensure result_text is a string and not empty
            result_text = str(result_text).strip()
            if not result_text:
                logger.error("LLM API returned empty string content")
                logger.error(f"Full message: {str(message)}")
                logger.error(f"Full response: {str(data)}")
                raise ValueError("LLM API returned empty content string.")
            
            # Log response (safe) - now we know result_text is a non-empty string
            logger.info(
                f"LLM API call completed in {elapsed:.2f}s, "
                f"response_length={len(result_text)}"
            )
            
            return result_text
        
        except requests.exceptions.Timeout:
            logger.error(f"LLM request timed out after {self.timeout}s")
            raise TimeoutError(f"LLM request timed out after {self.timeout} seconds")
        
        except requests.exceptions.ConnectionError as e:
            endpoint = f"{self.base_url}/chat/completions"
            logger.error(f"LLM API connection failed: {e}")
            logger.error(f"Failed to connect to: {endpoint}")
            logger.error(f"Base URL: {self.base_url}")
            logger.error(f"Provider: {self.provider}")
            
            # Check if it's a connection refused error (server not running)
            error_str = str(e).lower()
            if "connection refused" in error_str or "errno 111" in error_str:
                logger.error("Connection refused - vLLM server may not be running or not accessible")
                raise ValueError(
                    f"Connection refused to LLM server at {self.base_url}. "
                    "Please check if the vLLM server is running and accessible. "
                    "You can test with: curl {}/v1/models".format(self.base_url)
                )
            else:
                raise ValueError(
                    f"Failed to connect to LLM server at {self.base_url}. "
                    "Please check if the server is running and accessible."
                )
        
        except requests.exceptions.RequestException as e:
            endpoint = f"{self.base_url}/chat/completions"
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

