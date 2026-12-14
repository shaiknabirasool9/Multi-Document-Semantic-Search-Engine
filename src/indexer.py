import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import COLLECTION_NAME, DATA_DIR, DB_PATH, MODEL_NAME
from src.loaders import load_all_documents

model = None
client = chromadb.PersistentClient(path=str(DB_PATH))
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"},
)


def get_embedding_model():
    global model
    if model is None:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(MODEL_NAME)
    return model


def index_documents(force_reindex: bool = False) -> int:
    if collection.count() > 0 and not force_reindex:
        return collection.count()

    records = load_all_documents(DATA_DIR)

    if force_reindex:
        existing = collection.get().get("ids") or []
        if existing:
            collection.delete(ids=existing)

    if not records:
        return 0

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=250,
        chunk_overlap=30,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_ids = []
    all_chunks = []
    all_metadatas = []

    for record in records:
        chunks = splitter.split_text(record["text"])
        base_meta = record["metadata"]
        stem = base_meta["source"].rsplit(".", 1)[0]

        for idx, chunk in enumerate(chunks):
            chunk_id = f"{stem}::p{base_meta['page']}::c{idx}"
            meta = {
                **base_meta,
                "chunk_index": idx,
            }
            all_ids.append(chunk_id)
            all_chunks.append(chunk)
            all_metadatas.append(meta)

    embeddings = get_embedding_model().encode(
        all_chunks,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    collection.upsert(
        ids=all_ids,
        documents=all_chunks,
        embeddings=embeddings.tolist(),
        metadatas=all_metadatas,
    )
    return len(all_chunks)