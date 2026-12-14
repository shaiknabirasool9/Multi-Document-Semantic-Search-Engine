from src.indexer import index_documents
from src.search_engine import keyword_search, search_documents
from src.evaluator import TEST_CASES, evaluate_queries, summarize_evaluations


def main():
    print("=" * 65)
    print("MULTI-DOCUMENT SEMANTIC SEARCH WITH METADATA FILTERING")
    print("=" * 65)

    total_chunks = index_documents(force_reindex=True)
    print(f"Indexed {total_chunks} total chunks across all TXT/PDF files.\n")

    questions = [
        "How do I protect my work laptop?",
        "How many annual leave days do I receive?",
        "What is the parental leave policy?",
        "How much notice must an employee give?",
        "Can employees work from home?",
        "What are the core working hours?",
        "How should overtime be approved?",
        "How do I report an absence?",
        "How often are performance reviews conducted?",
        "How are travel expenses reimbursed?",
    ]

    for index, question in enumerate(questions, start=1):
        print(f"\n[Query {index}] {question}")
        search_documents(question, top_k=3)

    print("\n[Metadata Filter] Leave policy for HR documents")
    search_documents("How much parental leave is available?", top_k=3, category="hr")

    print("\n[Keyword vs Semantic] Annual leave")
    print("Keyword results:")
    for result in keyword_search("annual leave", top_k=3):
        print(f"  {result['source']} [ID: {result['id']}] Score={result['score']}")
    print("Semantic results:")
    search_documents("annual leave", top_k=3)

    evaluations = evaluate_queries(search_documents, TEST_CASES, k=3)
    summary = summarize_evaluations(evaluations)
    print("\nRetrieval evaluation @3")
    print(
        f"  Precision@3: {summary['precision_at_k']:.2%} | "
        f"Recall@3: {summary['recall_at_k']:.2%} | "
        f"MRR: {summary['mrr']:.4f}"
    )
    for evaluation in evaluations:
        print(
            f"  {evaluation['question']}: "
            f"P@3={evaluation['precision_at_k']:.2%}, "
            f"R@3={evaluation['recall_at_k']:.2%}, "
            f"RR={evaluation['reciprocal_rank']:.4f}"
        )


if __name__ == "__main__":
    main()