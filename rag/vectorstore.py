"""
Manages the Qdrant vector store: upsert documents and expose a search interface.
"""

from typing import List
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from rag.embeddings import embed_texts
import uuid
import os

COLLECTION_NAME = "finmind_kb"
VECTOR_SIZE = 384  # bge-small-en-v1.5

_client: QdrantClient | None = None


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(
            url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            api_key=os.getenv("QDRANT_API_KEY"),
        )
    return _client


def ensure_collection() -> None:
    client = get_client()
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )


def upsert_documents(texts: List[str], metadata: List[dict]) -> None:
    ensure_collection()
    client = get_client()
    vectors = embed_texts(texts)
    points = [
        PointStruct(id=str(uuid.uuid4()), vector=vec.tolist(), payload={**meta, "text": txt})
        for vec, txt, meta in zip(vectors, texts, metadata)
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)


def search(query_vector: List[float], top_k: int = 5) -> List[dict]:
    client = get_client()
    results = client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_vector,
        limit=top_k,
    )
    return [{"text": r.payload.get("text", ""), "score": r.score, "metadata": r.payload} for r in results]
