import streamlit as st

from src.config import DATA_DIR, DOCUMENT_CATEGORIES, TOP_K
from src.indexer import collection, index_documents
from src.search_engine import search_documents
from src.evaluator import TEST_CASES, evaluate_queries, summarize_evaluations

st.set_page_config(
    page_title="Semantic Search Engine — Lesson 23",
    page_icon="🔍",
    layout="wide",
)


def get_indexed_metadata_options() -> tuple[list[str], list[str], list[str]]:
    """Fetch distinct sources, categories, and file types currently stored in ChromaDB."""
    if collection.count() == 0:
        return [], [], []

    existing = collection.get(include=["metadatas"])
    metadatas = existing.get("metadatas") or []

    sources = sorted({m["source"] for m in metadatas if "source" in m})
    categories = sorted({m["category"] for m in metadatas if "category" in m})
    file_types = sorted({m["file_type"] for m in metadatas if "file_type" in m})
    return sources, categories, file_types


# Ensure initial documents in data/ are indexed on first load
if "initialized" not in st.session_state:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    st.session_state.initialized = True


# --- Sidebar: Document Upload & Metadata Filters ---
with st.sidebar:
    st.header("📄 Document Ingestion")
    uploaded_files = st.file_uploader(
        "Upload TXT or PDF files",
        type=["txt", "pdf"],
        accept_multiple_files=True,
    )
    upload_category = st.selectbox(
        "Assign category to uploaded files",
        options=["hr", "security", "benefits", "finance", "general"],
        index=4,
    )

    if st.button("Upload & Re-index", use_container_width=True, disabled=not uploaded_files):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        for uf in uploaded_files:
            dest = DATA_DIR / uf.name
            dest.write_bytes(uf.getvalue())
            DOCUMENT_CATEGORIES[uf.name] = upload_category

        with st.spinner("Chunking and generating MiniLM embeddings..."):
            total = index_documents(force_reindex=True)
        st.success(f"Indexed {total} chunks across all files in data/.")

    if st.button("Force Re-index Existing Files", use_container_width=True):
        with st.spinner("Re-indexing data/ directory..."):
            total = index_documents(force_reindex=True)
        st.info(f"Collection now holds {total} chunks.")

    st.divider()
    st.header("🎛️ Search & Metadata Filters")

    sources, categories, file_types = get_indexed_metadata_options()

    top_k = st.slider("Top-K results", min_value=1, max_value=10, value=TOP_K)

    selected_category = st.selectbox(
        "Filter by Category",
        options=["All"] + categories,
    )
    selected_file_type = st.selectbox(
        "Filter by File Type",
        options=["All"] + file_types,
    )
    selected_source = st.selectbox(
        "Filter by Source File",
        options=["All"] + sources,
    )

    st.caption(f"Total indexed chunks: **{collection.count()}**")


# --- Main Search Workspace ---
st.title("🔍 Multi-Document Semantic Search Engine")
st.caption("Powered by `all-MiniLM-L6-v2` embeddings and persistent `ChromaDB`")

query = st.text_input(
    "Ask a question across your documents",
    placeholder="e.g., How many annual leave days do employees receive?",
)

if st.button("Search", type="primary") or query:
    if not query.strip():
        st.warning("Please enter a search query.")
    elif collection.count() == 0:
        st.error("The ChromaDB collection is empty. Upload a TXT or PDF file in the sidebar first.")
    else:
        category_filter = None if selected_category == "All" else selected_category
        type_filter = None if selected_file_type == "All" else selected_file_type
        source_filter = None if selected_source == "All" else selected_source

        results = search_documents(
            question=query,
            top_k=top_k,
            source=source_filter,
            file_type=type_filter,
            category=category_filter,
            display=False,
        )

        if not results:
            st.info("No matching chunks found for the selected metadata filters.")
        else:
            st.subheader(f"Top {len(results)} Results")
            for item in results:
                similarity = round(max(0.0, 1.0 - item["distance"]), 4)
                with st.container(border=True):
                    col1, col2 = st.columns([4, 1])
                    with col1:
                        st.markdown(
                            f"**#{item['rank']} — `{item['source']}`** "
                            f"(Page {item['page']}, Chunk #{item['chunk_index']})"
                        )
                    with col2:
                        st.markdown(f"**Similarity:** `{similarity}`")

                    st.write(item["document"])
                    st.caption(
                        f"Category: `{item['category']}` • Type: `{item['file_type']}` "
                        f"• Cosine Distance: `{item['distance']}` • ID: `{item['id']}`"
                    )

st.divider()
st.subheader("Retrieval Evaluation")
st.caption(
    "Scores use the manually labeled test queries and all indexed documents, "
    "without the active search filters."
)
if st.button("Evaluate labeled queries", disabled=collection.count() == 0):
    with st.spinner("Evaluating labeled queries..."):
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

    metric_columns = st.columns(3)
    metric_columns[0].metric(f"Precision@{top_k}", f"{summary['precision_at_k']:.2%}")
    metric_columns[1].metric(f"Recall@{top_k}", f"{summary['recall_at_k']:.2%}")
    metric_columns[2].metric("MRR", f"{summary['mrr']:.4f}")
    st.dataframe(
        [
            {
                "Question": item["question"],
                f"Precision@{top_k}": f"{item['precision_at_k']:.2%}",
                f"Recall@{top_k}": f"{item['recall_at_k']:.2%}",
                "Reciprocal Rank": f"{item['reciprocal_rank']:.4f}",
            }
            for item in evaluations
        ],
        hide_index=True,
        width="stretch",
    )