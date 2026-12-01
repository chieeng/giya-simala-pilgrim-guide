"""Retrieval-Augmented Generation for Giya.

Pipeline: load Markdown files -> chunk by "##" section -> embed locally with a multilingual
sentence-embedding model (fastembed, ONNX, no API cost) -> store in a FAISS vector index ->
retrieve the top-k chunks per question. If the embedding model can't load, a keyword search
is used instead so the app keeps working.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # English, Tagalog, Cebuano-friendly


@dataclass
class Chunk:
    source: str
    title: str
    text: str


def load_chunks(kb_dir: str | Path) -> list[Chunk]:
    """Split each Markdown file into one chunk per '## ' section, keeping the page title."""
    chunks: list[Chunk] = []
    for path in sorted(Path(kb_dir).glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        page_title = (re.search(r"^# (.+)$", raw, re.M) or [None, path.stem])[1]
        for sec in re.split(r"^## ", raw, flags=re.M)[1:]:
            heading, _, body = sec.partition("\n")
            title = f"{page_title} > {heading.strip()}"
            chunks.append(Chunk(source=path.name, title=title, text=f"{title}\n{body.strip()}"))
    return chunks


def _normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype="float32")
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-9, None)


class KnowledgeBase:
    def __init__(self, chunks: list[Chunk], use_embeddings: bool = True):
        self.chunks = chunks
        self.mode = "keyword"
        self.error = ""
        if use_embeddings:
            try:
                from fastembed import TextEmbedding
                self.model = TextEmbedding(EMBED_MODEL)
                vecs = self._embed([c.text for c in chunks])
                self.index = faiss.IndexFlatIP(vecs.shape[1])  # cosine similarity on normalized vectors
                self.index.add(vecs)
                self.mode = "vector"
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"

    def _embed(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.array(list(self.model.embed(texts))))

    def _keyword_search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        words = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2}
        scored = []
        for c in self.chunks:
            text = c.text.lower()
            score = sum(text.count(w) for w in words) + 3 * sum(w in c.title.lower() for w in words)
            scored.append((c, float(score)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [s for s in scored[:k] if s[1] > 0] or scored[:k]

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        if self.mode == "vector":
            try:
                scores, ids = self.index.search(self._embed([query]), k)
                return [(self.chunks[i], float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
            except Exception:
                pass
        return self._keyword_search(query, k)


def format_context(results: list[tuple[Chunk, float]]) -> str:
    return "\n\n".join(f"[Source: {c.source}]\n{c.text}" for c, _ in results)
