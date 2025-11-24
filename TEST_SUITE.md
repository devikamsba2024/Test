# WuChat RAG Test Suite

This document contains the test questions, expected answers, and validation criteria for the WuChat RAG system.

## Test Questions and Expected Answers

### Test 1: Business Programs List Query
**Question:** "List some of the business programs offered by Wichita State University"

**Expected Answer:**
- Should include multiple business programs from the W. Frank Barton School of Business
- Should mention at least: Business Administration (BBA), Business Analytics, MBA programs
- Should include both undergraduate and graduate programs
- Should provide a source link

**Expected Keywords:**
- Business Administration
- Business Analytics
- BBA
- MBA
- Accounting
- Finance

**Expected Source:** `Degree-Programs.md` or `Wichita-State-University-W.-Frank-Barton-School-of-Business.md`

**Category:** List Query

**Validation Criteria:**
- ✓ Addresses the question
- ✓ Contains multiple program names
- ✓ Includes source link
- ✓ Keyword match rate > 80%

---

### Test 2: Distinguished Faculty Query
**Question:** "Who are distinguished professors of Barton School?"

**Expected Answer:**
- Should list distinguished faculty members of the W. Frank Barton School of Business
- Should include names like: Sue Abdinnour, Gaylen Chandler, Steven Farmer
- Should mention their titles/positions
- Should provide contact information or source link

**Expected Keywords:**
- Sue Abdinnour
- Gaylen Chandler
- Steven Farmer
- distinguished

**Expected Source:** `Distinguished-Faculty,-by-college.md`

**Category:** List Query

**Validation Criteria:**
- ✓ Addresses the question
- ✓ Lists at least 3-4 faculty names
- ✓ Includes source link
- ✓ Keyword match rate > 75%

---

### Test 3: Data Science Program Query
**Question:** "Is Data Science in Masters programs being offered by Wichita State University?"

**Expected Answer:**
- Should clearly state "Yes" or confirm that Data Science MS is offered
- Should mention "Master of Science in Data Science" or "Data Science MS"
- May mention related programs (Bachelor's to Master's)
- Should provide source link

**Expected Keywords:**
- Data Science
- Master
- MS
- yes (or affirmative answer)

**Expected Source:** `Degree-Programs.md`

**Category:** Yes/No Query

**Validation Criteria:**
- ✓ Provides clear yes/no answer
- ✓ Mentions Data Science and Master's degree
- ✓ Includes source link
- ✓ Keyword match rate > 75%

---

### Test 4: Distinguished Faculty Alternative Query
**Question:** "What are the distinguished faculty of Barton School?"

**Expected Answer:**
- Should list distinguished faculty members (same as Test 2)
- Should include names: Sue Abdinnour, Gaylen Chandler, Steven Farmer
- Should provide source link

**Expected Keywords:**
- Sue Abdinnour
- Gaylen Chandler
- distinguished

**Expected Source:** `Distinguished-Faculty,-by-college.md`

**Category:** List Query

**Validation Criteria:**
- ✓ Addresses the question
- ✓ Lists faculty names
- ✓ Includes source link
- ✓ Keyword match rate > 75%

---

### Test 5: Business Analytics Program Query
**Question:** "Is Business Analytics program offered by WSU?"

**Expected Answer:**
- Should clearly state "Yes" or confirm that Business Analytics is offered
- Should mention Business Analytics program(s)
- May mention degree levels (Bachelor's, Master's, Certificate)
- Should provide source link

**Expected Keywords:**
- Business Analytics
- yes (or affirmative answer)
- offered
- WSU (or Wichita State University)

**Expected Source:** `Degree-Programs.md` or `Wichita-State-University-W.-Frank-Barton-School-of-Business.md`

**Category:** Yes/No Query

**Validation Criteria:**
- ✓ Provides clear yes/no answer
- ✓ Mentions Business Analytics program
- ✓ Includes source link
- ✓ Keyword match rate > 75%

---

## Test Results Summary

### Latest Run Results (2024)
- **Total Tests:** 4
- **Successful:** 4/4 (100%)
- **Average Keyword Match Rate:** 89.6%
- **Tests with Source Links:** 4/4 (100%)

### Performance Metrics
- All tests passed successfully
- All answers include source links
- High keyword match rate (89.6% average)
- LLM evaluation confirms accuracy

### Key Observations
1. **List Queries:** System successfully retrieves and presents multiple items from structured documents
2. **Yes/No Queries:** System provides clear, direct answers with confirmation
3. **Source Links:** All answers include relevant source URLs
4. **Adjacent Chunk Retrieval:** Working effectively for list-type queries (e.g., distinguished faculty)
5. **Hybrid Search:** 60/40 (semantic/BM25) weights provide good balance for keyword matching

---

## Running the Test Suite

To run the test suite:

```bash
# Copy test file to container
docker compose cp test_suite.py wuchat-rag:/app/test_suite.py

# Run tests
docker compose exec wuchat-rag python /app/test_suite.py
```

Results are saved to `test_results.json` in the container.

---

## Adding New Tests

To add a new test case, edit `test_suite.py` and add to the `TEST_QUESTIONS` list:

```python
{
    "question": "Your test question here",
    "expected_keywords": ["keyword1", "keyword2"],
    "expected_source": "Document-Name.md",
    "category": "list_query"  # or "yes_no_query", "factual_query", etc.
}
```

---

## Validation Methods

The test suite uses multiple validation methods:

1. **Keyword Matching:** Checks if expected keywords appear in the answer
2. **Source Verification:** Verifies that expected source documents are retrieved
3. **LLM Evaluation:** Uses an LLM to evaluate answer quality, accuracy, and completeness
4. **Manual Review:** Test results can be manually reviewed in `test_results.json`

---

## Notes

- Tests are designed to validate both retrieval accuracy and answer quality
- LLM evaluation provides nuanced assessment beyond simple keyword matching
- Test suite can be extended with additional questions as the system evolves
- Results are timestamped for tracking improvements over time

