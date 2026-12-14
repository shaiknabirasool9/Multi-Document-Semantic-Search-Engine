import os
import shutil
from pathlib import Path

import gradio as gr
import spaces
from sentence_transformers import SentenceTransformer

import src.indexer as indexer_module
from src.config import DATA_DIR, DOCUMENT_CATEGORIES, MODEL_NAME, TOP_K
from src.evaluator import TEST_CASES, evaluate_queries, summarize_evaluations
from src.indexer import collection, index_documents
from src.search_engine import keyword_search, search_documents


if os.environ.get("SPACE_ID"):
    indexer_module.model = SentenceTransformer(MODEL_NAME, device="cuda")


RESULT_HEADERS = [
    "Rank",
    "Source",
    "Type",
    "Category",
    "Page",
    "Chunk",
    "Similarity / score",
    "Text",
]


def _filtered_value(value: str | None) -> str | None:
    return None if value in (None, "", "All") else value


def _result_rows(results: list[dict]) -> list[list]:
    rows = []
    for item in results:
        score = (
            max(0.0, 1.0 - item["distance"])
            if "distance" in item
            else item["score"]
        )
        rows.append(
            [
                item["rank"],
                item["source"],
                item["file_type"],
                item["category"],
                item["page"],
                item["chunk_index"],
                round(score, 4),
                item["document"],
            ]
        )
    return rows


def _filter_dropdown_updates() -> tuple[dict, dict, dict]:
    if collection.count() == 0:
        sources, categories, file_types = [], [], []
    else:
        metadatas = collection.get(include=["metadatas"]).get("metadatas") or []
        sources = sorted({item["source"] for item in metadatas if "source" in item})
        categories = sorted(
            {item["category"] for item in metadatas if "category" in item}
        )
        file_types = sorted(
            {item["file_type"] for item in metadatas if "file_type" in item}
        )

    return (
        gr.update(choices=["All", *sources], value="All"),
        gr.update(choices=["All", *categories], value="All"),
        gr.update(choices=["All", *file_types], value="All"),
    )


@spaces.GPU(duration=120)
def initialize_space() -> tuple[str, dict, dict, dict]:
    total = collection.count()
    if total == 0:
        total = index_documents()
    message = (
        f"Ready — {total} chunks indexed."
        if total
        else "No extractable sample documents found. Upload a TXT or PDF file."
    )
    return message, *_filter_dropdown_updates()


@spaces.GPU(duration=120)
def run_semantic_search(
    question: str,
    top_k: int,
    category: str,
    file_type: str,
    source: str,
    compare_keywords: bool,
) -> tuple[list[list], list[list], str]:
    if not question or not question.strip():
        return [], [], "Enter a search question."

    if collection.count() == 0:
        index_documents()

    filters = {
        "category": _filtered_value(category),
        "file_type": _filtered_value(file_type),
        "source": _filtered_value(source),
    }
    semantic = search_documents(
        question,
        top_k=top_k,
        display=False,
        **filters,
    )
    keyword = (
        keyword_search(question, top_k=top_k, **filters) if compare_keywords else []
    )
    return (
        _result_rows(semantic),
        _result_rows(keyword),
        f"Showing {len(semantic)} semantic result(s).",
    )


def run_keyword_search(
    question: str,
    top_k: int,
    category: str,
    file_type: str,
    source: str,
) -> tuple[list[list], str]:
    if not question or not question.strip():
        return [], "Enter a search question."
    if collection.count() == 0:
        return [], "The index is empty. Wait for initialization or re-index documents."

    results = keyword_search(
        question,
        top_k=top_k,
        category=_filtered_value(category),
        file_type=_filtered_value(file_type),
        source=_filtered_value(source),
    )
    return _result_rows(results), f"Showing {len(results)} keyword result(s)."


@spaces.GPU(duration=120)
def upload_and_reindex(
    uploaded_files: list[str] | None,
    category: str,
) -> tuple[str, dict, dict, dict]:
    if not uploaded_files:
        return "Choose at least one TXT or PDF file.", *_filter_dropdown_updates()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for uploaded_file in uploaded_files:
        source_path = Path(uploaded_file)
        if source_path.suffix.lower() not in {".txt", ".pdf"}:
            raise ValueError(f"Unsupported file type: {source_path.name}")
        target_path = DATA_DIR / source_path.name
        shutil.copyfile(source_path, target_path)
        DOCUMENT_CATEGORIES[target_path.name] = category

    total = index_documents(force_reindex=True)
    return f"Indexed {total} chunks across the documents.", *_filter_dropdown_updates()


@spaces.GPU(duration=120)
def force_reindex() -> tuple[str, dict, dict, dict]:
    total = index_documents(force_reindex=True)
    return f"Re-indexed {total} chunks.", *_filter_dropdown_updates()


@spaces.GPU(duration=120)
def evaluate_retrieval(top_k: int) -> tuple[str, list[list]]:
    if collection.count() == 0:
        return "The index is empty.", []

    evaluations = evaluate_queries(
        lambda question, top_k: search_documents(
            question,
            top_k=top_k,
            display=False,
        ),
        TEST_CASES,
        k=top_k,
    )
    summary = summarize_evaluations(evaluations)
    metrics = (
        f"**Precision@{top_k}:** {summary['precision_at_k']:.2%}  \n"
        f"**Recall@{top_k}:** {summary['recall_at_k']:.2%}  \n"
        f"**MRR:** {summary['mrr']:.4f}"
    )
    rows = [
        [
            item["question"],
            f"{item['precision_at_k']:.2%}",
            f"{item['recall_at_k']:.2%}",
            f"{item['reciprocal_rank']:.4f}",
        ]
        for item in evaluations
    ]
    return metrics, rows


with gr.Blocks(title="Multi-Document Semantic Search Engine") as demo:
    gr.Markdown(
        "# Multi-Document Semantic Search Engine\n"
        "Search TXT and PDF documents using MiniLM embeddings, metadata filters, "
        "and a keyword baseline."
    )
    status = gr.Markdown("Preparing the document index...")

    with gr.Tab("Search"):
        question = gr.Textbox(
            label="Question",
            placeholder="e.g., How many annual leave days do employees receive?",
        )
        with gr.Row():
            top_k = gr.Slider(1, 10, value=TOP_K, step=1, label="Top-K")
            compare_keywords = gr.Checkbox(
                label="Compare keyword results",
                value=False,
            )
        with gr.Row():
            category_filter = gr.Dropdown(["All"], value="All", label="Category")
            type_filter = gr.Dropdown(["All"], value="All", label="File type")
            source_filter = gr.Dropdown(["All"], value="All", label="Source file")
        with gr.Row():
            semantic_button = gr.Button("Semantic search", variant="primary")
            keyword_button = gr.Button("Keyword search")
        semantic_results = gr.Dataframe(
            headers=RESULT_HEADERS,
            datatype=["number", "str", "str", "str", "number", "number", "number", "str"],
            type="array",
            interactive=False,
            wrap=True,
            label="Semantic results",
        )
        keyword_results = gr.Dataframe(
            headers=RESULT_HEADERS,
            datatype=["number", "str", "str", "str", "number", "number", "number", "str"],
            type="array",
            interactive=False,
            wrap=True,
            label="Keyword results",
        )

        semantic_button.click(
            run_semantic_search,
            inputs=[
                question,
                top_k,
                category_filter,
                type_filter,
                source_filter,
                compare_keywords,
            ],
            outputs=[semantic_results, keyword_results, status],
        )
        question.submit(
            run_semantic_search,
            inputs=[
                question,
                top_k,
                category_filter,
                type_filter,
                source_filter,
                compare_keywords,
            ],
            outputs=[semantic_results, keyword_results, status],
        )
        keyword_button.click(
            run_keyword_search,
            inputs=[question, top_k, category_filter, type_filter, source_filter],
            outputs=[keyword_results, status],
        )

    with gr.Tab("Documents"):
        uploaded_files = gr.File(
            label="Upload TXT or PDF files",
            file_count="multiple",
            file_types=[".txt", ".pdf"],
            type="filepath",
        )
        upload_category = gr.Dropdown(
            ["hr", "security", "benefits", "finance", "general"],
            value="general",
            label="Category for uploaded documents",
        )
        upload_button = gr.Button("Upload and re-index", variant="primary")
        reindex_button = gr.Button("Force re-index bundled and uploaded files")
        upload_button.click(
            upload_and_reindex,
            inputs=[uploaded_files, upload_category],
            outputs=[status, source_filter, category_filter, type_filter],
        )
        reindex_button.click(
            force_reindex,
            outputs=[status, source_filter, category_filter, type_filter],
        )

    with gr.Tab("Evaluation"):
        evaluation_k = gr.Slider(1, 10, value=TOP_K, step=1, label="Evaluation K")
        evaluate_button = gr.Button("Evaluate labeled queries", variant="primary")
        evaluation_summary = gr.Markdown()
        evaluation_results = gr.Dataframe(
            headers=["Question", "Precision@K", "Recall@K", "Reciprocal Rank"],
            datatype=["str", "str", "str", "str"],
            type="array",
            interactive=False,
            wrap=True,
        )
        evaluate_button.click(
            evaluate_retrieval,
            inputs=[evaluation_k],
            outputs=[evaluation_summary, evaluation_results],
        )

    demo.load(
        initialize_space,
        outputs=[status, source_filter, category_filter, type_filter],
    )


demo.queue()

if __name__ == "__main__":
    demo.launch()
