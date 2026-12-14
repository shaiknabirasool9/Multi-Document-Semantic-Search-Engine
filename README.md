---
title: Multi-Document Semantic Search Engine
emoji: 🔍
colorFrom: blue
colorTo: purple
sdk: gradio
python_version: 3.12.12
app_file: gradio_app.py
short_description: Search TXT and PDF documents with MiniLM embeddings
---

# Multi-Document Semantic Search Engine

A Streamlit and Gradio application for indexing TXT and PDF documents, searching their content by meaning, and evaluating retrieval quality.

## Project Name

**Multi-Document Semantic Search Engine**

## Problem Statement

Finding a useful passage across multiple long documents can be difficult when the wording of a search question differs from the wording in the documents. This project extracts and chunks local TXT/PDF files, indexes their MiniLM embeddings in ChromaDB, and retrieves semantically similar passages with source metadata.

## Technologies Used

- Python
- Streamlit and Gradio for web interfaces
- Sentence Transformers with `sentence-transformers/all-MiniLM-L6-v2`
- ChromaDB for persistent vector storage
- LangChain text splitters for chunking
- pypdf for PDF text extraction

## Architecture / Workflow

![Semantic search project architecture](docs/architecture.svg)

1. Read TXT files and extract text page-by-page from PDFs.
2. Attach source, type, category, and page metadata.
3. Split text into overlapping chunks.
4. Generate normalized MiniLM embeddings and upsert them into ChromaDB.
5. Embed each question, retrieve the nearest chunks, and optionally filter by source, type, or category.
6. Display passages with their source metadata. The evaluation view reports Precision@K, Recall@K, and MRR against manually labeled demo queries.

## Key Features

- Multi-file TXT and PDF ingestion, including file uploads in the sidebar.
- Persistent ChromaDB indexing and re-indexing.
- Semantic search with top-K results and source metadata.
- Filters for document source, file type, and category.
- Keyword-overlap search for comparison with semantic retrieval.
- Labeled-query evaluation with Precision@K, Recall@K, and MRR.

## Hugging Face Spaces

The Hugging Face version uses `gradio_app.py`, a Gradio interface with
ZeroGPU-compatible callbacks; `app.py` remains the Streamlit entry point. On a
compatible Space, the first visit downloads the MiniLM model and indexes the
bundled sample documents. Space storage is temporary, so uploaded files and the
ChromaDB index can be lost when the Space restarts; bundled documents are
indexed again automatically.

## Project Contribution

The project implements document extraction, chunking, embedding generation, vector indexing, metadata-aware retrieval, a keyword-search baseline, and interactive Streamlit and Gradio interfaces. It also includes labeled evaluation queries and ranking metrics.

## Challenges Faced

- Preserving document and page metadata through extraction, chunking, and retrieval.
- Keeping the persistent index in sync when documents are re-indexed.
- Handling native dependency compatibility in the local Windows/Python environment; PyArrow is constrained below version 24 in `requirements.txt`.
- Image-only or scanned PDFs may not contain extractable text. OCR is not currently included; the local `scanned_policy.pdf` yields no text, so it is excluded from the public deployment. A searchable handbook PDF is included instead.

## Outcomes / Results

The application can search multiple indexed files and display the matching chunks with their source metadata. Evaluation scores are calculated when **Evaluate labeled queries** is selected in the app. The included labels refer to the example handbook and IT security document; edit the labels in `src/evaluator.py` if those documents or chunking settings change.

## Future Enhancements

- Add OCR for scanned PDFs.
- Add persistent hosted vector storage for deployments that need data to survive restarts.
- Add authentication and access controls before hosting private documents.
- Expand the relevance labels and evaluation set for new document collections.
- Add hybrid ranking that combines keyword and vector retrieval.

## Project Structure

```text
semantic_search_engine/
├── data/
│   ├── employee_handbook.txt
│   ├── employee_handbook.pdf
│   ├── it_security_policy.txt
├── database/
│   └── .gitkeep              # Local ChromaDB data is generated and not committed
├── docs/
│   ├── architecture.svg
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── evaluator.py
│   ├── indexer.py
│   ├── loaders.py
│   └── search_engine.py
├── app.py
├── gradio_app.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Run Locally

From the project directory, create and activate a virtual environment, then install the dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Start the app:

```powershell
python -m streamlit run app.py
```

On the first run, select **Force Re-index Existing Files** in the sidebar to index the documents included in `data/`. Upload TXT or PDF documents there to add documents; re-indexing rebuilds the collection from the files currently in `data/`.

The command-line demo can also be run with:

```powershell
python main.py
```

The first indexing/search operation downloads the MiniLM model if it is not already cached.

## Deploy to Streamlit Community Cloud

The app is deployed from the `main` branch of [the GitHub repository](https://github.com/shaiknabirasool9/Multi-Document-Semantic-Search-Engine) at [multi-document-semantic-search-engine.streamlit.app](https://multi-document-semantic-search-engine.streamlit.app/). Its entry point is `app.py`; dependencies come from the root `requirements.txt`. The bundled searchable PDF and TXT documents are indexed in the deployed app. Use **Force Re-index Existing Files** after a rebuild or restart if the local index has reset.

**Storage note:** the local ChromaDB directory and uploaded files are stored on the app's local filesystem. Streamlit-hosted local storage may be reset when the app restarts or is rebuilt. For durable production data, use hosted persistent storage and re-index after deployments when needed.

**Before publishing:** review every file under `data/` and remove anything private, licensed, or otherwise unsuitable for a public repository. The example app has no authentication; do not use it to host confidential documents publicly.

## GitHub Publishing Status

The project is published on the `main` branch of the GitHub repository linked above. The local scanned PDF is intentionally excluded because it contains no extractable text; generated ChromaDB files and secrets are also excluded.
