#!/usr/bin/env python3
"""Test script for GPT-OSS-20B model via OpenRouter."""

import os
import sys

# Set environment variables before importing
os.environ["WUCHAT_LLM_PROVIDER"] = "openrouter"
os.environ["OPENROUTER_MODEL"] = "openai/gpt-oss-20b"
os.environ["WUCHAT_LOG_LEVEL"] = "DEBUG"

from wuchat_rag.api import answer_question

def test_gpt_oss_20b():
    """Test GPT-OSS-20B model with a simple question."""
    print("=" * 60)
    print("Testing GPT-OSS-20B Model via OpenRouter")
    print("=" * 60)
    print(f"Provider: openrouter")
    print(f"Model: {os.getenv('OPENROUTER_MODEL')}")
    print("=" * 60)
    print()
    
    # Simple test question
    test_query = "What programs does WSU offer?"
    
    print(f"Test Query: {test_query}")
    print("-" * 60)
    print()
    
    try:
        result = answer_question(test_query)
        
        print("=" * 60)
        print("RESULT:")
        print("=" * 60)
        print(f"Answer: {result['answer']}")
        print()
        print(f"Query: {result['query']}")
        print(f"Number of chunks retrieved: {result['num_chunks_retrieved']}")
        print()
        if result.get('sources'):
            print("Sources:")
            for i, source in enumerate(result['sources'], 1):
                print(f"  {i}. {source}")
        print("=" * 60)
        print("✓ Test completed successfully!")
        return True
        
    except Exception as e:
        print("=" * 60)
        print("ERROR:")
        print("=" * 60)
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        print("=" * 60)
        print("✗ Test failed!")
        return False

if __name__ == "__main__":
    success = test_gpt_oss_20b()
    sys.exit(0 if success else 1)

