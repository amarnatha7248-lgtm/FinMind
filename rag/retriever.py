"""
High-level retriever: given a natural-language query, returns the top-k
most relevant document chunks from the knowledge base.
"""

from rag.embeddings import embed_query
from rag.vectorstore import search


def retrieve_context(query: str, top_k: int = 4) -> str:
    query_vec = embed_query(query).tolist()
    results = search(query_vec, top_k=top_k)
    chunks = [r["text"] for r in results if r["score"] > 0.35]
    if not chunks:
        return "No relevant context found."
    return "\n\n---\n\n".join(chunks)
