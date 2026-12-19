"""Search over lecture passages: BM25 (exact words) + dense embeddings (meaning), merged by rank.

A passage is a chunk from chunking.py plus its sentences with their own timestamps, so an answer can cite
the second a sentence was spoken. Everything fits in memory (a 12-lecture course is a few hundred
passages), so there is no database: one JSON file and one NumPy array.
"""
import json
import math
import re
from collections import Counter

import numpy as np

from . import config
from .chunking import ChunkParams, sentences
from .ingest import load_corpus
from .schema import Chunk, Transcript

STOPWORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "did", "do", "does", "for", "from", "had", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its", "me", "my", "of", "on", "or", "our", "she", "so", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "to", "was", "we", "were", "what", "when", "where", "which", "who", "why", "will", "with", "would", "you", "your", "he", "his", "her", "about"])
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # what bge v1.5 was trained with
SPEAKER_TAG = re.compile(r"\[(?:UNKNOWN|SPEAKER_\d+)\]\s*")
RRF_K = 60  # standard constant; a larger value flattens the difference between ranks


def tokenize(text: str) -> list[str]:
    """Lowercase words without stopwords. A light plural strip lets "loops" match "loop"."""
    out = []
    for w in re.findall(r"[a-z0-9_]+", text.lower()):
        if w in STOPWORDS:
            continue
        out.append(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w)
    return out


class BM25:
    """Okapi BM25: rare query words count more (idf), repeats count less each time (k1), long passages are
    penalized (b)."""

    def __init__(self, docs: list[list[str]], k1: float = 1.2, b: float = 0.75):
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = sum(self.len) / max(len(docs), 1) or 1.0
        df = Counter(w for d in docs for w in set(d))
        self.idf = {w: math.log(1 + (len(docs) - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tf))
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            out[i] = sum(self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + norm) for w in set(query) if w in tf)
        return out


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal rank fusion: a passage scores 1/(k + rank) in each list. It needs only ranks, because BM25
    scores and cosine similarities are not on the same scale."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            score[i] = score.get(i, 0.0) + 1 / (k + rank)
    return sorted(score, key=lambda i: (-score[i], i))


def build_passages() -> list[dict]:
    """Every ingested episode's chunks, with sentence timestamps and the slide text shown meanwhile."""
    out = []
    for ep in load_corpus():
        chunk_path = config.CHUNKS / f"{ep.episode_id}.jsonl"
        if not chunk_path.exists():
            continue
        tr = Transcript.model_validate_json((config.TRANSCRIPTS / f"{ep.episode_id}.json").read_text(encoding="utf-8"))
        sents = [{"start": s[0].start, "end": s[-1].end, "text": " ".join(w.text.strip() for w in s)}
                 for s in sentences(tr.words, ChunkParams().pause_break)]
        for line in chunk_path.read_text(encoding="utf-8").splitlines():
            c = Chunk.model_validate_json(line)
            inside = [s for s in sents if s["start"] >= c.start - 0.01 and s["end"] <= c.end + 0.01]
            out.append({"id": c.chunk_id, "episode": c.episode_id, "start": c.start, "end": c.end,
                        "text": SPEAKER_TAG.sub("", c.text), "slide": c.slide_text, "sentences": inside})
    return out


def doc_text(p: dict, slides: bool = True) -> str:
    return p["text"] + ("\n" + p["slide"] if slides and p["slide"] else "")


_embedder = None


def embed(texts: list[str]) -> np.ndarray:
    """Unit-length vectors, so a dot product is the cosine similarity."""
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(config.EMBED_MODEL, device="cpu")
    return _embedder.encode(texts, normalize_embeddings=True, batch_size=32).astype(np.float32)


class Index:
    def __init__(self, passages: list[dict], vectors: np.ndarray, slides: bool = True):
        self.passages, self.vectors = passages, vectors
        self.bm25 = BM25([tokenize(doc_text(p, slides)) for p in passages])

    @classmethod
    def build(cls, slides: bool = True) -> "Index":
        passages = build_passages()
        return cls(passages, embed([doc_text(p, slides) for p in passages]), slides)

    def save(self):
        config.INDEX.mkdir(parents=True, exist_ok=True)
        (config.INDEX / "passages.json").write_text(json.dumps(self.passages), encoding="utf-8")
        np.save(config.INDEX / "vectors.npy", self.vectors)

    @classmethod
    def load(cls) -> "Index":
        path = config.INDEX / "passages.json"
        if not path.exists():
            raise SystemExit("no index yet: run `uv run spokenrag index` first")
        return cls(json.loads(path.read_text(encoding="utf-8")), np.load(config.INDEX / "vectors.npy"))

    def search(self, query: str, k: int = 5, mode: str = "hybrid", depth: int = 50) -> list[int]:
        """Positions of the best k passages. mode: bm25 | dense | hybrid."""
        rankings = []
        if mode in ("bm25", "hybrid"):
            s = self.bm25.scores(tokenize(query))
            rankings.append([int(i) for i in np.argsort(-s, kind="stable")[:depth] if s[i] > 0])
        if mode in ("dense", "hybrid"):
            s = self.vectors @ embed([QUERY_PREFIX + query])[0]
            rankings.append([int(i) for i in np.argsort(-s, kind="stable")[:depth]])
        return (rrf(rankings) if len(rankings) > 1 else rankings[0])[:k]
