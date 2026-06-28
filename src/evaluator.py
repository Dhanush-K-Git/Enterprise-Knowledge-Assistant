from typing import List, Dict, Any
from anthropic import Anthropic
from dotenv import load_dotenv
import os
import json

load_dotenv()

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


# ── Test Cases ────────────────────────────────────────────────────────────────
DEFAULT_TEST_CASES = [
    {
        "question": "What is the employee leave policy?",
        "expected_keywords": ["leave", "days", "annual", "policy"],
        "category": "HR Policy"
    },
    {
        "question": "What is the refund policy for customers?",
        "expected_keywords": ["refund", "days", "policy", "return"],
        "category": "Customer FAQ"
    },
    {
        "question": "How do I reset my password?",
        "expected_keywords": ["password", "reset", "email", "account"],
        "category": "Technical Guide"
    },
    {
        "question": "What are the compliance requirements?",
        "expected_keywords": ["compliance", "requirement", "regulation"],
        "category": "Compliance"
    },
    {
        "question": "What is the company's data privacy policy?",
        "expected_keywords": ["data", "privacy", "policy", "personal"],
        "category": "Compliance"
    }
]


# ── Metrics ───────────────────────────────────────────────────────────────────
def keyword_coverage_score(answer: str, expected_keywords: List[str]) -> float:
    """
    Check what percentage of expected keywords appear in the answer.
    Simple but effective metric for answer relevance.
    """
    answer_lower = answer.lower()
    matched = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
    return round(matched / len(expected_keywords), 2) if expected_keywords else 0.0


def has_source_citation(response: Dict[str, Any]) -> bool:
    """Check if the response includes source citations."""
    return len(response.get("sources", [])) > 0


def is_hallucination_safe(answer: str) -> bool:
    """
    Check if the answer contains hallucination indicators.
    These phrases suggest Claude made something up.
    """
    hallucination_phrases = [
        "i think", "i believe", "probably", "might be",
        "i'm not sure", "i assume", "generally speaking",
        "typically", "usually"
    ]
    answer_lower = answer.lower()
    return not any(phrase in answer_lower for phrase in hallucination_phrases)


def llm_quality_score(question: str, answer: str, sources: List[Dict]) -> Dict[str, Any]:
    """
    Use Claude itself to evaluate the answer quality.
    This is called LLM-as-judge evaluation.
    """
    source_text = ", ".join([s.get("document", "") for s in sources]) or "None"

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=300,
        messages=[{
            "role": "user",
            "content": f"""Evaluate this Q&A pair and return a JSON object only.

Question: {question}
Answer: {answer}
Sources cited: {source_text}

Rate on these criteria (0.0 to 1.0):
- relevance: Does the answer address the question?
- clarity: Is the answer clear and well structured?
- citation: Are sources properly mentioned?
- hallucination_risk: 0.0 means high risk, 1.0 means safe

Return ONLY this JSON:
{{
    "relevance": 0.0,
    "clarity": 0.0,
    "citation": 0.0,
    "hallucination_risk": 0.0,
    "overall": 0.0
}}"""
        }]
    )

    try:
        text = response.content[0].text.strip()
        # Clean up markdown if present
        text = text.replace("```json", "").replace("```", "").strip()
        return json.loads(text)
    except Exception:
        return {
            "relevance": 0.0,
            "clarity": 0.0,
            "citation": 0.0,
            "hallucination_risk": 0.0,
            "overall": 0.0
        }


# ── Full Evaluation ───────────────────────────────────────────────────────────
def evaluate_response(
    question: str,
    response: Dict[str, Any],
    expected_keywords: List[str] = []
) -> Dict[str, Any]:
    """
    Run all evaluation metrics on a single response.
    Returns a complete evaluation report.
    """
    answer = response.get("answer", "")
    sources = response.get("sources", [])

    keyword_score = keyword_coverage_score(answer, expected_keywords)
    citation_present = has_source_citation(response)
    hallucination_safe = is_hallucination_safe(answer)
    llm_scores = llm_quality_score(question, answer, sources)

    return {
        "question": question,
        "keyword_coverage": keyword_score,
        "has_citations": citation_present,
        "hallucination_safe": hallucination_safe,
        "llm_judge_scores": llm_scores,
        "retrieval_confidence": response.get("confidence", 0.0),
        "chunks_used": response.get("chunks_used", 0)
    }


def run_evaluation(ask_fn) -> List[Dict[str, Any]]:
    """
    Run all default test cases through the RAG system.
    ask_fn is the ask() function from rag_chain.py
    """
    results = []
    print(f"Running evaluation on {len(DEFAULT_TEST_CASES)} test cases...\n")

    for i, test in enumerate(DEFAULT_TEST_CASES, 1):
        print(f"Test {i}/{len(DEFAULT_TEST_CASES)}: {test['question']}")
        try:
            response = ask_fn(test["question"])
            evaluation = evaluate_response(
                question=test["question"],
                response=response,
                expected_keywords=test["expected_keywords"]
            )
            evaluation["category"] = test["category"]
            results.append(evaluation)
            print(f"  ✓ Done — Confidence: {evaluation['retrieval_confidence']}")
        except Exception as e:
            print(f"  ✗ Error: {e}")
            results.append({
                "question": test["question"],
                "error": str(e),
                "category": test["category"]
            })

    return results


def print_evaluation_report(results: List[Dict[str, Any]]):
    """Print a readable evaluation summary."""
    print("\n" + "="*60)
    print("EVALUATION REPORT")
    print("="*60)

    valid = [r for r in results if "error" not in r]

    if not valid:
        print("No valid results to report.")
        return

    avg_keyword = sum(r["keyword_coverage"] for r in valid) / len(valid)
    avg_confidence = sum(r["retrieval_confidence"] for r in valid) / len(valid)
    citations_present = sum(1 for r in valid if r["has_citations"])
    hallucination_safe = sum(1 for r in valid if r["hallucination_safe"])

    print(f"Total Tests     : {len(results)}")
    print(f"Passed          : {len(valid)}")
    print(f"Avg Keyword Score : {avg_keyword:.2f}")
    print(f"Avg Confidence  : {avg_confidence:.2f}")
    print(f"Citations Present : {citations_present}/{len(valid)}")
    print(f"Hallucination Safe: {hallucination_safe}/{len(valid)}")
    print("="*60)