from src.config import TOP_K
from src.indexer import collection, get_embedding_model
import re


def build_where_filter(
    source: str | None = None,
    file_type: str | None = None,
    category: str | None = None,
) -> dict | None:
    conditions = []
    if source:
        conditions.append({"source": source})
    if file_type:
        conditions.append({"file_type": file_type})
    if category:
        conditions.append({"category": category})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def search_documents(
    question: str,
    top_k: int = TOP_K,
    source: str | None = None,
    file_type: str | None = None,
    category: str | None = None,
    display: bool = True,
) -> list[dict]:
    if not question.strip():
        raise ValueError("Search question cannot be empty.")

    where_filter = build_where_filter(
        source=source,
        file_type=file_type,
        category=category,
    )

    query_embedding = get_embedding_model().encode(question, normalize_embeddings=True)
    available_results = collection.count()
    if available_results == 0:
        return []

    results = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=min(top_k, available_results),
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    formatted_results = []
    for i, (chunk_id, doc, meta, dist) in enumerate(
        zip(ids, documents, metadatas, distances), start=1
    ):
        item = {
            "rank": i,
            "id": chunk_id,
            "document": doc,
            "source": meta["source"],
            "file_type": meta["file_type"],
            "category": meta["category"],
            "page": meta["page"],
            "chunk_index": meta["chunk_index"],
            "distance": round(float(dist), 4),
        }
        formatted_results.append(item)

        if display:
            print(f"\n  Result {i} [ID: {chunk_id}]")
            print(
                f"  Metadata : source={meta['source']} | type={meta['file_type']} "
                f"| category={meta['category']} | page={meta['page']}"
            )
            print(f"  Distance : {item['distance']}")
            print(f"  Text     : {doc}")

    return formatted_results


def keyword_search(
    question: str,
    top_k: int = TOP_K,
    source: str | None = None,
    file_type: str | None = None,
    category: str | None = None,
) -> list[dict]:
    """Run a simple keyword-overlap search for comparison with semantic search."""
    if not question.strip():
        raise ValueError("Search question cannot be empty.")

    where_filter = build_where_filter(
        source=source,
        file_type=file_type,
        category=category,
    )
    stored = collection.get(
        where=where_filter,
        include=["documents", "metadatas"],
    )
    ids = stored.get("ids") or []
    documents = stored.get("documents") or []
    metadatas = stored.get("metadatas") or []

    query_terms = set(re.findall(r"[a-z0-9]+", question.lower()))
    ranked = []
    for chunk_id, document, metadata in zip(ids, documents, metadatas):
        document_terms = set(re.findall(r"[a-z0-9]+", document.lower()))
        overlap = len(query_terms & document_terms)
        if overlap:
            ranked.append(
                {
                    "id": chunk_id,
                    "document": document,
                    "source": metadata["source"],
                    "file_type": metadata["file_type"],
                    "category": metadata["category"],
                    "page": metadata["page"],
                    "chunk_index": metadata["chunk_index"],
                    "score": overlap,
                }
            )

    ranked.sort(
        key=lambda item: (-item["score"], item["source"], item["chunk_index"]),
    )
    for rank, item in enumerate(ranked[:top_k], start=1):
        item["rank"] = rank
    return ranked[:top_k]