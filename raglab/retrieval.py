"""FAISS inner-product retrieval over normalized document vectors."""

from raglab.corpus import DOCUMENTS, Document


class FaissRetriever:
    def __init__(self, embed, *, embed_query=None):
        import faiss

        self.embed_query = embed if embed_query is None else embed_query
        self.documents = list(DOCUMENTS.values())
        vectors = self._matrix(embed, [
            f"{doc.title}\n{doc.text}" for doc in self.documents
        ])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def _matrix(self, embed, texts: list[str]):
        import faiss
        import numpy as np

        vectors = np.ascontiguousarray(embed(texts), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError("Unexpected embedding dimensions")
        if not np.isfinite(vectors).all() or (np.linalg.norm(vectors, axis=1) == 0).any():
            raise ValueError("Embeddings must be finite and nonzero")
        faiss.normalize_L2(vectors)
        return vectors

    def search(self, query: str, limit: int = 3) -> list[Document]:
        scores, rows = self.index.search(self._matrix(self.embed_query, [query]), self.index.ntotal)
        ranked = sorted(zip(scores[0], rows[0]),
                        key=lambda item: (-item[0], self.documents[item[1]].id))
        return [self.documents[row] for _, row in ranked[:limit]]
