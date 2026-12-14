from collections.abc import Callable


TEST_CASES = [
    {
        "question": "How do I protect my work laptop?",
        "relevant_ids": {"it_security_policy.txt::p1::c0"},
    },
    {
        "question": "How many annual leave days do I receive?",
        "relevant_ids": {
            "employee_handbook.txt::p1::c1",
            "employee_handbook.pdf::p1::c1",
        },
    },
    {
        "question": "What is the parental leave policy?",
        "relevant_ids": {
            "employee_handbook.txt::p1::c2",
            "employee_handbook.pdf::p1::c2",
        },
    },
    {
        "question": "How should overtime be approved?",
        "relevant_ids": {
            "employee_handbook.txt::p1::c6",
            "employee_handbook.pdf::p1::c5",
        },
    },
    {
        "question": "How are travel expenses reimbursed?",
        "relevant_ids": {
            "employee_handbook.txt::p1::c12",
            "employee_handbook.pdf::p2::c1",
        },
    },
]


def precision_at_k(results: list[dict], relevant_ids: set[str], k: int = 3) -> float:
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    if not relevant_ids:
        raise ValueError("relevant_ids cannot be empty.")
    relevant = sum(result["id"] in relevant_ids for result in results[:k])
    return relevant / k


def recall_at_k(results: list[dict], relevant_ids: set[str], k: int = 3) -> float:
    if k <= 0:
        raise ValueError("k must be greater than zero.")
    if not relevant_ids:
        raise ValueError("relevant_ids cannot be empty.")
    relevant = sum(result["id"] in relevant_ids for result in results[:k])
    return relevant / len(relevant_ids)


def reciprocal_rank(results: list[dict], relevant_ids: set[str]) -> float:
    if not relevant_ids:
        raise ValueError("relevant_ids cannot be empty.")
    for rank, result in enumerate(results, start=1):
        if result["id"] in relevant_ids:
            return 1 / rank
    return 0.0


def evaluate_queries(
    search_function: Callable[..., list[dict]],
    test_cases: list[dict],
    k: int = 3,
) -> list[dict]:
    evaluations = []
    for test_case in test_cases:
        results = search_function(test_case["question"], top_k=k)
        relevant_ids = set(test_case["relevant_ids"])
        evaluations.append(
            {
                "question": test_case["question"],
                "precision_at_k": precision_at_k(results, relevant_ids, k=k),
                "recall_at_k": recall_at_k(results, relevant_ids, k=k),
                "reciprocal_rank": reciprocal_rank(results, relevant_ids),
                "relevant_ids": test_case["relevant_ids"],
            }
        )
    return evaluations


def summarize_evaluations(evaluations: list[dict]) -> dict[str, float]:
    if not evaluations:
        raise ValueError("evaluations cannot be empty.")
    count = len(evaluations)
    return {
        "precision_at_k": sum(item["precision_at_k"] for item in evaluations) / count,
        "recall_at_k": sum(item["recall_at_k"] for item in evaluations) / count,
        "mrr": sum(item["reciprocal_rank"] for item in evaluations) / count,
    }
