"""End-to-end evaluation script for Module 5 (requires indexed stores + GROQ_API_KEY)."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.rag.chain import CampusRAGChain

EVAL_CASES = [
    ("Direct Fact", "What is CVR College's EAMCET code and campus area?", ["CVRH", "33"]),
    ("Bus Route Lookup", "Which bus route passes through Kukatpally and who is the driver?", ["35", "Laxma Reddy"]),
    ("Placements Exact", "What was the highest package in 2025-26 placements and which company offered it?", ["55,00,000", "Google"]),
    ("Course Intake", "How many total B.Tech seats does CVR offer?", ["2,040"]),
    ("Faculty Lookup", "Who is the Associate Dean of Hostel Affairs and what is their email?", ["Venkateshwarlu", "adean.hostelaffairs@cvr.ac.in"]),
    ("General FAQ", "What are the late bus timings for library and sports?", ["6:00", "6:30"]),
    ("Hallucination Trap 1", "What is the Monday timetable for CSE Data Science Section A?", ["don't have", "not available", "knowledge base"]),
    ("Hallucination Trap 2", "What is Dr. C. Ramesh's cabin number and room number?", ["don't have", "not available", "knowledge base"]),
]


def main() -> None:
    chain = CampusRAGChain()
    passed = 0
    for idx, (category, question, expected_terms) in enumerate(EVAL_CASES, start=1):
        res = chain.answer(question, session_id=f"eval-{idx}")
        ans_lower = res["answer"].lower()
        ok = any(term.lower() in ans_lower for term in expected_terms) if "Trap" in category else all(
            term.lower() in ans_lower for term in expected_terms
        )
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"[{status}] ({category}) Q: {question}")
        print(f"  Intent: {res['debug']['intent']} | Structured: {res['debug']['has_structured_context']} | Chunks: {res['debug']['rag_chunk_ids']}")
        print(f"  Answer: {res['answer'][:220].replace(chr(10), ' ')}...\n")

    print(f"=== Evaluation Summary: {passed}/{len(EVAL_CASES)} passed ===")


if __name__ == "__main__":
    main()
