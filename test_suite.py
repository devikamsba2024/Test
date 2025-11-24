#!/usr/bin/env python3
"""Test suite for WuChat RAG - validates answers using LLM evaluation."""

import json
import sys
from typing import Dict, List, Tuple
from datetime import datetime

from wuchat_rag.api import answer_question, get_rag_pipeline
from wuchat_rag.llm_client import get_llm_client
from wuchat_rag.config import settings

# Test questions from user interactions
TEST_QUESTIONS = [
    {
        "question": "List some of the business programs offered by Wichita State University",
        "expected_keywords": ["Business Administration", "Business Analytics", "BBA", "MBA", "Accounting", "Finance"],
        "expected_source": "Degree-Programs.md",
        "category": "list_query"
    },
    {
        "question": "Who are distinguished professors of Barton School?",
        "expected_keywords": ["Sue Abdinnour", "Gaylen Chandler", "Steven Farmer", "distinguished"],
        "expected_source": "Distinguished-Faculty",
        "category": "list_query"
    },
    {
        "question": "Is Data Science in Masters programs being offered by Wichita State University?",
        "expected_keywords": ["Data Science", "Master", "MS", "yes"],
        "expected_source": "Degree-Programs.md",
        "category": "yes_no_query"
    },
    {
        "question": "What are the distinguished faculty of Barton School?",
        "expected_keywords": ["Sue Abdinnour", "Gaylen Chandler", "distinguished"],
        "expected_source": "Distinguished-Faculty",
        "category": "list_query"
    },
    {
        "question": "Is Business Analytics program offered by WSU?",
        "expected_keywords": ["Business Analytics", "yes", "offered", "WSU"],
        "expected_source": "Degree-Programs.md",
        "category": "yes_no_query"
    }
]


def evaluate_answer_with_llm(
    question: str,
    answer: str,
    expected_keywords: List[str],
    llm_client
) -> Dict:
    """Use LLM to evaluate if the answer is correct.
    
    Args:
        question: Original question
        answer: Generated answer
        expected_keywords: Keywords that should appear in answer
        llm_client: LLM client for evaluation
        
    Returns:
        Dictionary with evaluation results
    """
    evaluation_prompt = f"""You are evaluating a RAG system answer. Determine if the answer is correct and complete.

Question: {question}

Expected Information: The answer should contain information about: {', '.join(expected_keywords)}

Generated Answer:
{answer}

Evaluate:
1. Does the answer address the question? (yes/no)
2. Does it contain the expected information? (yes/no/partial)
3. Is the answer accurate based on what you know about Wichita State University? (yes/no/uncertain)
4. Does it provide a source link if available? (yes/no)
5. Overall quality: (excellent/good/fair/poor)
6. Any issues or missing information? (brief description)

Format your response as JSON:
{{
    "addresses_question": "yes/no",
    "contains_expected_info": "yes/no/partial",
    "is_accurate": "yes/no/uncertain",
    "has_source_link": "yes/no",
    "quality": "excellent/good/fair/poor",
    "issues": "brief description"
}}
"""
    
    try:
        evaluation = llm_client.generate(
            prompt=evaluation_prompt,
            temperature=0.1,
            max_tokens=500
        )
        
        # Try to extract JSON from response
        import re
        json_match = re.search(r'\{[^}]+\}', evaluation, re.DOTALL)
        if json_match:
            eval_result = json.loads(json_match.group(0))
        else:
            # Fallback: parse manually
            eval_result = {
                "addresses_question": "yes" if "yes" in evaluation.lower() else "no",
                "contains_expected_info": "partial",
                "is_accurate": "uncertain",
                "has_source_link": "yes" if "source" in answer.lower() or "http" in answer.lower() else "no",
                "quality": "good",
                "issues": evaluation[:200]
            }
        
        return eval_result
    except Exception as e:
        return {
            "addresses_question": "uncertain",
            "contains_expected_info": "uncertain",
            "is_accurate": "uncertain",
            "has_source_link": "yes" if "source" in answer.lower() or "http" in answer.lower() else "no",
            "quality": "fair",
            "issues": f"Evaluation error: {str(e)}"
        }


def check_keywords_in_answer(answer: str, expected_keywords: List[str]) -> Dict:
    """Check if expected keywords appear in the answer.
    
    Returns:
        Dictionary with keyword match results
    """
    answer_lower = answer.lower()
    found_keywords = []
    missing_keywords = []
    
    for keyword in expected_keywords:
        if keyword.lower() in answer_lower:
            found_keywords.append(keyword)
        else:
            missing_keywords.append(keyword)
    
    return {
        "found": found_keywords,
        "missing": missing_keywords,
        "match_rate": len(found_keywords) / len(expected_keywords) if expected_keywords else 0
    }


def run_test_suite() -> Dict:
    """Run all test questions and evaluate results.
    
    Returns:
        Dictionary with test results
    """
    print("=" * 80)
    print("WuChat RAG Test Suite")
    print("=" * 80)
    print()
    
    llm_client = get_llm_client()
    results = []
    
    for i, test_case in enumerate(TEST_QUESTIONS, 1):
        print(f"\n{'=' * 80}")
        print(f"Test {i}/{len(TEST_QUESTIONS)}: {test_case['question']}")
        print(f"{'=' * 80}\n")
        
        try:
            # Get answer from RAG system
            print("Querying RAG system...")
            result = answer_question(test_case['question'])
            
            answer = result['answer']
            sources = result['sources']
            num_chunks = result['num_chunks_retrieved']
            
            print(f"✓ Answer generated ({num_chunks} chunks)")
            print(f"\nAnswer:\n{answer}\n")
            
            # Check keywords
            keyword_check = check_keywords_in_answer(answer, test_case['expected_keywords'])
            print(f"Keyword Check:")
            print(f"  Found: {len(keyword_check['found'])}/{len(test_case['expected_keywords'])}")
            if keyword_check['found']:
                print(f"  ✓ Found: {', '.join(keyword_check['found'][:5])}")
            if keyword_check['missing']:
                print(f"  ✗ Missing: {', '.join(keyword_check['missing'][:5])}")
            
            # Check source
            has_expected_source = any(
                test_case['expected_source'].lower() in s['source_file'].lower() 
                for s in sources
            )
            print(f"\nSource Check:")
            print(f"  Expected source: {test_case['expected_source']}")
            print(f"  Found in sources: {'✓ Yes' if has_expected_source else '✗ No'}")
            print(f"  Sources retrieved: {len(sources)}")
            for j, source in enumerate(sources[:3], 1):
                print(f"    {j}. {source['source_file']} (chunk {source['chunk_index']})")
            
            # LLM evaluation
            print(f"\nLLM Evaluation...")
            llm_eval = evaluate_answer_with_llm(
                test_case['question'],
                answer,
                test_case['expected_keywords'],
                llm_client
            )
            
            print(f"  Addresses question: {llm_eval.get('addresses_question', 'N/A')}")
            print(f"  Contains expected info: {llm_eval.get('contains_expected_info', 'N/A')}")
            print(f"  Is accurate: {llm_eval.get('is_accurate', 'N/A')}")
            print(f"  Has source link: {llm_eval.get('has_source_link', 'N/A')}")
            print(f"  Quality: {llm_eval.get('quality', 'N/A')}")
            if llm_eval.get('issues'):
                print(f"  Issues: {llm_eval['issues']}")
            
            # Store result
            test_result = {
                "question": test_case['question'],
                "category": test_case['category'],
                "answer": answer,
                "num_chunks": num_chunks,
                "sources": [
                    {
                        "file": s['source_file'],
                        "chunk": s['chunk_index'],
                        "score": s['similarity_score']
                    }
                    for s in sources[:5]
                ],
                "keyword_check": keyword_check,
                "has_expected_source": has_expected_source,
                "llm_evaluation": llm_eval,
                "timestamp": datetime.now().isoformat()
            }
            results.append(test_result)
            
        except Exception as e:
            print(f"✗ Error: {e}")
            results.append({
                "question": test_case['question'],
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            })
    
    # Summary
    print(f"\n{'=' * 80}")
    print("TEST SUMMARY")
    print(f"{'=' * 80}\n")
    
    total = len(results)
    successful = sum(1 for r in results if 'error' not in r and r.get('llm_evaluation', {}).get('addresses_question') == 'yes')
    keyword_match_avg = sum(
        r.get('keyword_check', {}).get('match_rate', 0) 
        for r in results if 'error' not in r
    ) / total if total > 0 else 0
    
    print(f"Total tests: {total}")
    print(f"Successful: {successful}/{total} ({successful/total*100:.1f}%)")
    print(f"Average keyword match rate: {keyword_match_avg*100:.1f}%")
    print(f"Tests with source links: {sum(1 for r in results if 'error' not in r and 'source' in r.get('answer', '').lower() or 'http' in r.get('answer', '').lower())}/{total}")
    
    return {
        "summary": {
            "total_tests": total,
            "successful": successful,
            "keyword_match_avg": keyword_match_avg,
            "timestamp": datetime.now().isoformat()
        },
        "results": results
    }


def save_test_results(results: Dict, filename: str = "test_results.json"):
    """Save test results to JSON file."""
    with open(filename, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Test results saved to {filename}")


if __name__ == "__main__":
    try:
        results = run_test_suite()
        save_test_results(results)
        
        # Exit with error code if any tests failed
        total = results['summary']['total_tests']
        successful = results['summary']['successful']
        if successful < total:
            sys.exit(1)
        else:
            sys.exit(0)
            
    except Exception as e:
        print(f"Test suite error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

