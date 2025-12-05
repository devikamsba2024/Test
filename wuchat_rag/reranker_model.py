"""Reranker model module for semantic reranking of retrieved chunks.

Uses BGE reranker model to improve retrieval accuracy by understanding
query-document relationships at a deeper semantic level.
"""

import logging
from typing import List, Tuple, Optional, Any
import torch

from .ingest import DocumentChunk
from .config import settings

logger = logging.getLogger(__name__)

# Global reranker model instance (lazy loaded)
_reranker_model = None
_reranker_tokenizer = None


def _get_device() -> str:
    """Auto-detect best device for reranker model.
    
    Returns:
        "cuda" if GPU available, "cpu" otherwise
    """
    if settings.RERANKER_DEVICE == "auto":
        # Enhanced GPU detection with diagnostics
        logger.debug("Auto-detecting device for reranker model...")
        
        # Check if CUDA is available
        cuda_available = torch.cuda.is_available()
        logger.debug(f"torch.cuda.is_available(): {cuda_available}")
        
        if cuda_available:
            try:
                # Get GPU information
                gpu_count = torch.cuda.device_count()
                current_device = torch.cuda.current_device() if gpu_count > 0 else None
                gpu_name = torch.cuda.get_device_name(current_device) if current_device is not None else "Unknown"
                
                logger.info(f"✓ GPU detected - using CUDA for reranker")
                logger.info(f"  GPU Count: {gpu_count}")
                logger.info(f"  Current Device: {current_device}")
                logger.info(f"  GPU Name: {gpu_name}")
                if current_device is not None:
                    logger.info(f"  GPU Memory: {torch.cuda.get_device_properties(current_device).total_memory / 1024**3:.2f} GB")
                return "cuda"
            except Exception as e:
                logger.warning(f"Error getting GPU info: {e}, falling back to CPU")
                return "cpu"
        else:
            # Provide diagnostic information
            logger.info("No GPU detected - using CPU for reranker")
            logger.debug("GPU detection diagnostics:")
            logger.debug(f"  torch.cuda.is_available(): {cuda_available}")
            try:
                import os
                cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "Not set")
                logger.debug(f"  CUDA_VISIBLE_DEVICES: {cuda_visible}")
            except Exception:
                pass
            
            # Check if we're in Docker without GPU access
            try:
                import os
                if os.path.exists("/.dockerenv"):
                    logger.warning(
                        "Running in Docker container. To enable GPU support:\n"
                        "  1. Install nvidia-docker2 on the host\n"
                        "  2. Use 'docker run --gpus all' or add 'deploy.reservations.devices' to docker-compose.yml\n"
                        "  3. Ensure NVIDIA drivers are installed on the host"
                    )
            except Exception:
                pass
            
            return "cpu"
    
    # Manual device setting
    device = settings.RERANKER_DEVICE
    if device == "cuda":
        if not torch.cuda.is_available():
            logger.warning(
                f"RERANKER_DEVICE is set to 'cuda' but CUDA is not available. "
                f"Falling back to CPU. Check GPU setup and Docker configuration."
            )
            return "cpu"
        else:
            logger.info(f"Using CUDA for reranker (manually configured)")
            try:
                gpu_name = torch.cuda.get_device_name(0)
                logger.info(f"  GPU: {gpu_name}")
            except Exception:
                pass
    
    return device


def _load_reranker_model() -> Tuple[Optional[Any], Optional[Any]]:
    """Lazy load reranker model and tokenizer from Hugging Face.
    
    Automatically downloads models from Hugging Face if not cached locally.
    Supports any compatible reranker model (BGE, Cohere, etc.).
    
    Returns:
        Tuple of (model, tokenizer) or (None, None) if loading fails
    """
    global _reranker_model, _reranker_tokenizer
    
    if _reranker_model is not None:
        return _reranker_model, _reranker_tokenizer
    
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        
        device = _get_device()
        model_name = settings.RERANKER_MODEL_NAME
        
        logger.info(f"Loading reranker model from Hugging Face: {model_name}")
        logger.info(f"Device: {device} (model will be downloaded if not cached)")
        
        # AutoTokenizer and AutoModelForSequenceClassification automatically
        # download from Hugging Face if the model is not already cached locally
        # They will show download progress automatically
        logger.info("Downloading tokenizer from Hugging Face...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=False  # Security: don't execute arbitrary code
        )
        
        logger.info("Downloading model from Hugging Face...")
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            trust_remote_code=False  # Security: don't execute arbitrary code
        )
        
        model.eval()  # Set to evaluation mode
        model.to(device)
        
        _reranker_model = model
        _reranker_tokenizer = tokenizer
        
        logger.info(f"✓ Successfully loaded reranker model: {model_name} on {device}")
        
        # Log model info if available
        if hasattr(model, 'config'):
            config = model.config
            if hasattr(config, 'hidden_size'):
                logger.info(f"  Model hidden size: {config.hidden_size}")
            if hasattr(config, 'num_labels'):
                logger.info(f"  Model num labels: {config.num_labels}")
        
        return model, tokenizer
        
    except ImportError:
        logger.warning(
            "transformers library not installed. Install with: pip install transformers accelerate"
        )
        return None, None
    except Exception as e:
        logger.error(f"Failed to load reranker model '{settings.RERANKER_MODEL_NAME}': {e}")
        logger.error(
            f"Make sure the model name is correct and accessible on Hugging Face. "
            f"Model name should be a valid Hugging Face model identifier "
            f"(e.g., 'BAAI/bge-reranker-v2-m3')."
        )
        logger.warning("Falling back to algorithmic reranking")
        return None, None


def is_reranker_available() -> bool:
    """Check if reranker model is available.
    
    Returns:
        True if reranker can be used, False otherwise
    """
    if not settings.USE_RERANKER_MODEL:
        return False
    
    model, tokenizer = _load_reranker_model()
    return model is not None and tokenizer is not None


def rerank_with_model(
    query: str,
    chunks: List[Tuple[DocumentChunk, float]],
    top_k: Optional[int] = None
) -> List[Tuple[DocumentChunk, float]]:
    """Rerank chunks using BGE reranker model.
    
    This function uses a cross-encoder model to score query-chunk pairs,
    providing better semantic understanding than algorithmic methods.
    
    Args:
        query: User query string
        chunks: List of (chunk, similarity_score) tuples to rerank
        top_k: Optional limit on number of chunks to rerank (for efficiency)
               If None, uses settings.RERANKER_TOP_K
        
    Returns:
        Reranked list of (chunk, reranker_score) tuples, sorted by score
        
    Note:
        Falls back to returning original chunks if model unavailable
    """
    if not chunks:
        return chunks
    
    model, tokenizer = _load_reranker_model()
    if model is None or tokenizer is None:
        logger.warning("Reranker model not available, returning original ranking")
        return chunks
    
    # Limit chunks to rerank for efficiency
    if top_k is None:
        top_k = settings.RERANKER_TOP_K
    
    chunks_to_rerank = chunks[:top_k] if len(chunks) > top_k else chunks
    remaining_chunks = chunks[top_k:] if len(chunks) > top_k else []
    
    if not chunks_to_rerank:
        return chunks
    
    device = _get_device()
    
    try:
        # Prepare query-chunk pairs
        pairs = []
        chunk_objects = []
        
        for chunk, _ in chunks_to_rerank:
            # BGE reranker v2 expects query-document pairs
            # Format: [query, document] for BGE v2 models
            pairs.append([query, chunk.text])
            chunk_objects.append(chunk)
        
        # Tokenize and get scores
        with torch.no_grad():
            # BGE reranker v2 uses specific tokenization
            inputs = tokenizer(
                pairs,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=512  # Reasonable limit for reranking
            ).to(device)
            
            # Get scores from model
            outputs = model(**inputs, return_dict=True)
            scores = outputs.logits.view(-1).float()
            
            # Convert to CPU for processing
            scores = scores.cpu().tolist()
        
        # Combine chunks with reranker scores
        reranked = [
            (chunk, score) for chunk, score in zip(chunk_objects, scores)
        ]
        
        # Sort by reranker score (descending)
        reranked.sort(key=lambda x: x[1], reverse=True)
        
        # Add remaining chunks (not reranked) with their original scores
        if remaining_chunks:
            reranked.extend(remaining_chunks)
        
        logger.info(
            f"Reranked {len(chunks_to_rerank)} chunks using {settings.RERANKER_MODEL_NAME}"
        )
        
        return reranked
        
    except Exception as e:
        logger.error(f"Error during reranking: {e}")
        logger.warning("Falling back to original ranking")
        return chunks

