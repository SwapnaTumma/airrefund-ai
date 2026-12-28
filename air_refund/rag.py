"""Hybrid retrieval: FAISS (meaning) + BM25 (exact words), combined with rank fusion."""
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

POLICY_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
Embedder = Callable[[list[str]], np.ndarray]


@dataclass(frozen=True)
class Chunk:
    id: str
    title: str
    text: str
    source: str
    url: str
    authority: str
    verified: str


def load_chunks(folder: Path = POLICY_DIR) -> list[Chunk]:
    """One chunk per '## [ID] Title' section, so a citation points to one rule."""
    chunks = []
    for path in sorted(folder.glob("*.md")):
        head, *sections = re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)
        meta = dict(line.split(": ", 1) for line in head.strip().splitlines() if ": " in line)
        for section in sections:
            match = re.match(r"\[([A-Z0-9-]+)\] (.+)\n([\s\S]+)", section)
            if not match:
                raise ValueError(f"{path.name}: section must start with '## [ID] Title'")
            chunks.append(Chunk(match[1], match[2].strip(), match[3].strip(),
                                meta["source"], meta["url"], meta["authority"], meta["verified"]))
    if len({c.id for c in chunks}) != len(chunks):
        raise ValueError("Policy section IDs must be unique")
    return chunks


def default_embedder() -> Embedder:
    from fastembed import TextEmbedding  # downloads a small model on first use

    model = TextEmbedding(EMBED_MODEL)
    return lambda texts: np.array(list(model.embed(texts)), dtype="float32")


_STOP = set("a an and are be but by can did do for from get had has have i if in is it me my not of on or the they to was what when with you".split())


def _words(text: str) -> list[str]:
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]


class PolicyIndex:
    def __init__(self, chunks: Optional[list[Chunk]] = None, embedder: Optional[Embedder] = None):
        self.chunks = chunks or load_chunks()
        self.by_id = {c.id: c for c in self.chunks}
        texts = [f"{c.title}. {c.text}" for c in self.chunks]
        self.bm25 = BM25Okapi([_words(t) for t in texts])
        self.embedder = embedder
        self.faiss = None
        if embedder:
            vectors = self._embed(texts)
            self.faiss = faiss.IndexFlatIP(vectors.shape[1])  # inner product of unit vectors = cosine
            self.faiss.add(vectors)

    @property
    def mode(self) -> str:
        return "hybrid (FAISS + BM25)" if self.faiss else "keyword only (BM25)"

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.ascontiguousarray(self.embedder(texts), dtype="float32")
        faiss.normalize_L2(vectors)
        return vectors

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        scores = self.bm25.get_scores(_words(query))
        rankings = [[i for i in np.argsort(-scores) if scores[i] > 0]]
        if self.faiss:
            rankings.append([int(i) for i in self.faiss.search(self._embed([query]), len(self.chunks))[1][0]])
        fused: dict[int, float] = {}
        for ranking in rankings:  # reciprocal rank fusion
            for rank, i in enumerate(ranking):
                fused[int(i)] = fused.get(int(i), 0) + 1 / (60 + rank)
        return [self.chunks[i] for i in sorted(fused, key=fused.get, reverse=True)[:k]]


def build_index() -> PolicyIndex:
    """Use embeddings if the model can be downloaded, otherwise keep working on keywords."""
    try:
        return PolicyIndex(embedder=default_embedder())
    except Exception as error:  # offline, blocked network, or no disk space
        print(f"Embedding model unavailable, using keyword search only: {error}")
        return PolicyIndex()
