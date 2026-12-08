import hashlib
import re
from pathlib import Path
from typing import Any
import uuid


from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QDRANT_PATH = PROJECT_ROOT / "models" / "qdrant_store"
COLLECTION_NAME = "enterprise_documents"
VECTOR_SIZE = 384


def get_client() -> QdrantClient:
    """Create a persistent local Qdrant client."""
    QDRANT_PATH.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(QDRANT_PATH))


def ensure_collection(client: QdrantClient) -> None:
    """Create the document collection when it does not exist."""
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=VECTOR_SIZE,
                distance=Distance.COSINE,
            ),
        )


def stable_id(source: str, chunk_id: int, text: str) -> str:
    """Generate a deterministic UUID for a document chunk."""
    raw = f"{source}|{chunk_id}|{text}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]
    return str(uuid.UUID(hex=digest))


def index_chunks(
    chunks: list[dict[str, Any]],
    vectors: list[list[float]],
) -> int:
    """Store embedded chunks and metadata in Qdrant."""
    if len(chunks) != len(vectors):
        raise ValueError("Each chunk must have one embedding.")

    client = get_client()
    ensure_collection(client)

    points = []

    for chunk, vector in zip(chunks, vectors):
        point_id = stable_id(
            chunk["source"],
            chunk["chunk_id"],
            chunk["text"],
        )

        points.append(
            PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "file_type": chunk.get("file_type", "unknown"),
                    "chunk_id": chunk["chunk_id"],
                },
            )
        )

    if points:
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points,
            wait=True,
        )

    client.close()
    return len(points)


def vector_search(
    query_vector: list[float],
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Retrieve semantically similar chunks from Qdrant."""
    client = get_client()
    ensure_collection(client)

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=limit,
        with_payload=True,
    )

    results = [
        {
            **(point.payload or {}),
            "score": float(point.score),
        }
        for point in response.points
    ]

    client.close()
    return results


def load_all_chunks() -> list[dict[str, Any]]:
    """Read stored document chunks for BM25 retrieval."""
    client = get_client()
    ensure_collection(client)

    results = []
    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        results.extend(point.payload or {} for point in points)

        if offset is None:
            break

    client.close()
    return results


def tokenize(text: str) -> list[str]:
    """Basic lowercase word tokenizer for BM25."""
    return re.findall(r"\b\w+\b", text.lower())


def bm25_search(
    query: str,
    documents: list[dict[str, Any]],
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Retrieve chunks using keyword-based BM25 ranking."""
    if not documents:
        return []

    from rank_bm25 import BM25Okapi

    corpus = [tokenize(doc.get("text", "")) for doc in documents]

    if not any(corpus):
        return []

    model = BM25Okapi(corpus)
    scores = model.get_scores(tokenize(query))

    ranked = sorted(
        zip(documents, scores),
        key=lambda item: item[1],
        reverse=True,
    )

    return [{**document, "score": float(score)} for document, score in ranked[:limit]]


def reciprocal_rank_fusion(
    rankings: list[list[dict[str, Any]]],
    k: int = 60,
) -> list[dict[str, Any]]:
    """Merge search rankings using Reciprocal Rank Fusion."""
    merged = {}

    for ranking in rankings:
        for rank, document in enumerate(ranking, start=1):
            key = stable_id(
                document.get("source", ""),
                int(document.get("chunk_id", 0)),
                document.get("text", ""),
            )

            if key not in merged:
                merged[key] = {
                    **document,
                    "rrf_score": 0.0,
                }

            merged[key]["rrf_score"] += 1.0 / (k + rank)

    return sorted(
        merged.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )


def hybrid_search(
    query: str,
    query_vector: list[float],
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Combine Qdrant vector retrieval and BM25 with RRF."""
    vector_results = vector_search(query_vector, limit=limit)

    stored_documents = load_all_chunks()

    keyword_results = bm25_search(
        query,
        stored_documents,
        limit=limit,
    )

    fused = reciprocal_rank_fusion(
        [
            vector_results,
            keyword_results,
        ]
    )

    return fused[:limit]


if __name__ == "__main__":
    print("DAY 4 - HYBRID SEARCH SMOKE TEST")

    sample_a = {"text": "customer churn prediction", "source": "a.txt", "chunk_id": 0}
    sample_b = {"text": "revenue forecasting", "source": "b.txt", "chunk_id": 0}

    fused = reciprocal_rank_fusion(
        [
            [sample_a, sample_b],
            [sample_b, sample_a],
        ]
    )

    assert fused
    assert fused[0]["rrf_score"] > 0

    print("RRF ranked documents:", len(fused))
    print("Hybrid ranking smoke test PASSED.")
