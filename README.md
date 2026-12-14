# Multi-Document Semantic Search Engine

A Streamlit application for indexing TXT and PDF documents, searching their content by meaning, and evaluating retrieval quality.

## Project Name

**Multi-Document Semantic Search Engine**

## Problem Statement

Finding a useful passage across multiple long documents can be difficult when the wording of a search question differs from the wording in the documents. This project extracts and chunks local TXT/PDF files, indexes their MiniLM embeddings in ChromaDB, and retrieves semantically similar passages with source metadata.

## Technologies Used

- Python
- Streamlit for the web interface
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

## Project Contribution

The project implements document extraction, chunking, embedding generation, vector indexing, metadata-aware retrieval, a keyword-search baseline, and an interactive Streamlit interface. It also includes labeled evaluation queries and ranking metrics.

## Challenges Faced

- Preserving document and page metadata through extraction, chunking, and retrieval.
- Keeping the persistent index in sync when documents are re-indexed.
- Handling native dependency compatibility in the local Windows/Python environment; PyArrow is constrained below version 24 in `requirements.txt`.
- Image-only or scanned PDFs may not contain extractable text. OCR is not currently included; the local `scanned_policy.pdf` yields no text, so it is excluded from the public deployment.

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

1. Create a GitHub repository and push the project files. Do not commit the local Chroma database, virtual environment, credentials, or confidential documents. The scanned PDF is excluded by `.gitignore`.
2. In Streamlit Community Cloud, create an app from that repository.
3. Select the intended branch and set the main file path to `app.py`.
4. Deploy. The platform installs dependencies from the root `requirements.txt`.
5. Use **Force Re-index Existing Files** to index the bundled example documents, or upload documents in the app.

**Storage note:** the local ChromaDB directory and uploaded files are stored on the app's local filesystem. Streamlit-hosted local storage may be reset when the app restarts or is rebuilt. For durable production data, use hosted persistent storage and re-index after deployments when needed.

**Before publishing:** review every file under `data/` and remove anything private, licensed, or otherwise unsuitable for a public repository. The example app has no authentication; do not use it to host confidential documents publicly.

## Publish to GitHub

This project is initialized locally on the `main` branch, but it has no commits or GitHub remote yet. After reviewing the bundled documents for sensitive content, create an empty GitHub repository and run:

```powershell
git add .
git commit -m "Prepare semantic search app for deployment"
git remote add origin https://github.com/<your-account>/<your-repository>.git
git push -u origin main
```

Then connect that GitHub repository to Streamlit Community Cloud using the deployment steps above.
