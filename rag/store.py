"""Vector store (NumPy, exact cosine search) and a keyword baseline (TF-IDF)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from rag import config


def _normalise(vectors) -> np.ndarray:
    matrix = np.asarray(vectors, dtype=np.float32)
    length = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.where(length == 0, 1, length)


def _embedding_text(chunk: dict) -> str:
    return f"{chunk['title']}. {chunk['section']}. {chunk['text']}"


def build_index(chunks: list[dict], embedder, folder: Path = config.INDEX_DIR) -> None:
    if not chunks:
        raise ValueError("no chunks to index")
    vectors = _normalise(embedder.embed_documents([_embedding_text(c) for c in chunks]))
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "vectors.npy", vectors)
    (folder / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    (folder / "meta.json").write_text(json.dumps(
        {"embed_model": embedder.embed_model, "chunks": len(chunks)}), encoding="utf-8")


def _best(chunks: list[dict], scores: np.ndarray, k: int, topic: str | None) -> list[dict]:
    """Highest scores first, at most a few passages from the same document."""
    hits, per_document = [], {}
    for i in np.argsort(-scores, kind="stable"):
        chunk = chunks[i]
        if topic and chunk["topic"] != topic:
            continue
        used = per_document.get(chunk["pmcid"], 0)
        if used >= config.MAX_CHUNKS_PER_DOCUMENT:
            continue
        per_document[chunk["pmcid"]] = used + 1
        hits.append({**chunk, "score": float(scores[i])})
        if len(hits) == k:
            break
    return hits


class VectorStore:
    def __init__(self, folder: Path, embedder):
        if not (folder / "meta.json").exists():
            raise FileNotFoundError("No index. Run: python -m rag.cli index")
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if meta["embed_model"] != embedder.embed_model:
            raise ValueError("The index was built with another embedding model. Rebuild it.")
        self.chunks = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        self.vectors = np.load(folder / "vectors.npy", allow_pickle=False)
        if len(self.chunks) != len(self.vectors):
            raise ValueError("The index files do not match. Rebuild the index.")
        self.embedder = embedder

    def search(self, query: str, k: int = config.TOP_K, topic: str | None = None) -> list[dict]:
        vector = _normalise(self.embedder.embed_query(query))
        return _best(self.chunks, self.vectors @ vector, k, topic)


class KeywordStore:
    """Baseline for the evaluation: matches words, not meaning."""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([_embedding_text(c) for c in chunks])

    def search(self, query: str, k: int = config.TOP_K, topic: str | None = None) -> list[dict]:
        scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        return _best(self.chunks, scores, k, topic)