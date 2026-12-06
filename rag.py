"""Small retrieval-augmented generation pipeline over technical notes.

    chunk (markdown-aware) -> retrieve (BM25 | LSA | dense | hybrid RRF) -> generate with citations

Everything except the optional dense retriever and LLM generators runs on numpy alone,
so retrieval *and* answer evaluation work offline and in CI without API keys.

    python rag.py "What does MULH do?"
    python rag.py --retriever hybrid --generator openai "Why stall on a load-use hazard?"
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DOC_DIR = Path(__file__).parent / "docs"
CACHE_DIR = Path(__file__).parent / ".cache"
EMBED_MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-haiku-4-5")
REFUSAL = "I don't know based on the provided notes."


# --------------------------------------------------------------------------- chunking
@dataclass(frozen=True)
class Chunk:
    id: str          # "<file>#<n>", used for citations
    source: str      # file name
    heading: str     # "Doc title > Section" (markdown chunking only)
    text: str

    @property
    def indexed_text(self) -> str:
        """Text that gets embedded/indexed: the heading path adds context words."""
        return f"{self.heading}\n{self.text}" if self.heading else self.text


_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`(])")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_RE.split(text.strip()) if s.strip()]


def chunk_fixed(text: str, size: int = 120, overlap: int = 30) -> list[str]:
    """Baseline: overlapping windows of `size` words (ignores structure)."""
    words = text.split()
    step = size - overlap
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words) - overlap, 1), step)]


def chunk_markdown(text: str, max_words: int = 90, overlap_sents: int = 1) -> list[tuple[str, str]]:
    """Split on headings, then pack whole sentences into chunks of <= max_words.

    Returns (heading_path, chunk_text) pairs. Consecutive chunks of one section share
    `overlap_sents` sentences so a fact split across a boundary is still retrievable.
    """
    title, section, out = "", "", []
    blocks: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        if m := re.match(r"^(#+)\s+(.*)", line):
            if len(m.group(1)) == 1:
                title, section = m.group(2).strip(), ""
            else:
                section = m.group(2).strip()
            blocks.append((" > ".join(p for p in (title, section) if p), []))
        elif line.strip():
            if not blocks:
                blocks.append(("", []))
            blocks[-1][1].append(line.strip())
    for heading, lines in blocks:
        sents = split_sentences(" ".join(lines))
        cur: list[str] = []
        for s in sents:
            if cur and sum(len(x.split()) for x in cur) + len(s.split()) > max_words:
                out.append((heading, " ".join(cur)))
                cur = cur[-overlap_sents:] if overlap_sents else []
            cur.append(s)
        if cur:
            out.append((heading, " ".join(cur)))
    return out


def load_chunks(doc_dir: Path | str = DOC_DIR, strategy: str = "markdown") -> list[Chunk]:
    chunks = []
    for path in sorted(Path(doc_dir).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if strategy == "markdown":
            parts = chunk_markdown(text)
        elif strategy == "fixed":
            parts = [("", c) for c in chunk_fixed(text)]
        else:
            raise ValueError(f"unknown chunking strategy {strategy!r}")
        for i, (heading, body) in enumerate(parts):
            chunks.append(Chunk(f"{path.name}#{i}", path.name, heading, body))
    return chunks


# --------------------------------------------------------------------------- text processing
STOPWORDS = set("""a an and are as at be by can do does for from has have how i if in into is it
its my of on or so that the their then there these this to was what when where which while who
why will with would you your me we our than also not no one many much only same such each any
""".split())

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-.$][a-z0-9]+)*")


def stem(w: str) -> str:
    """Tiny suffix stripper so inflections match (writes/write, misses/miss, stored/store).

    Not Porter: just plural, -ing and -ed removal followed by dropping a final "e".
    """
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith(("sses", "xes", "zes", "ches", "shes")):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    elif len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    if len(w) > 3 and w.endswith("e"):
        w = w[:-1]
    return w


def tokenize(text: str) -> list[str]:
    toks = []
    for t in _TOKEN_RE.findall(text.lower()):
        t = t.strip(".")
        if t and t not in STOPWORDS and len(t) > 1:
            toks.append(stem(t))
    return toks


# --------------------------------------------------------------------------- retrievers
@dataclass
class Hit:
    chunk: Chunk
    score: float

    # dict-style access keeps older callers (h["id"], h["source"]) working
    def __getitem__(self, key):
        return {"id": self.chunk.id, "source": self.chunk.source, "text": self.chunk.text,
                "score": self.score}[key]


class Retriever:
    name = "base"

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks

    def scores(self, query: str) -> np.ndarray:
        raise NotImplementedError

    def search(self, query: str, k: int = 3) -> list[Hit]:
        s = self.scores(query)
        top = np.argsort(-s, kind="stable")[:k]
        return [Hit(self.chunks[i], float(s[i])) for i in top]


class BM25Retriever(Retriever):
    """Okapi BM25 over stemmed tokens (k1=1.5, b=0.75)."""
    name = "bm25"

    def __init__(self, chunks, k1: float = 1.5, b: float = 0.75):
        super().__init__(chunks)
        self.k1, self.b = k1, b
        docs = [tokenize(c.indexed_text) for c in chunks]
        self.vocab = {t: i for i, t in enumerate(sorted({t for d in docs for t in d}))}
        self.tf = np.zeros((len(docs), len(self.vocab)), dtype=np.float32)
        for r, d in enumerate(docs):
            for t, n in Counter(d).items():
                self.tf[r, self.vocab[t]] = n
        self.dl = self.tf.sum(1)
        self.avgdl = float(self.dl.mean())
        df = (self.tf > 0).sum(0)
        n = len(docs)
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)

    def idf_of(self, term: str) -> float:
        """IDF of a (stemmed) term; unseen terms get the maximum IDF."""
        i = self.vocab.get(term)
        return float(self.idf[i]) if i is not None else float(self.idf.max())

    def scores(self, query):
        cols = [self.vocab[t] for t in tokenize(query) if t in self.vocab]
        if not cols:
            return np.zeros(len(self.chunks), dtype=np.float32)
        tf = self.tf[:, cols]
        norm = self.k1 * (1 - self.b + self.b * self.dl / self.avgdl)
        return (self.idf[cols] * tf * (self.k1 + 1) / (tf + norm[:, None])).sum(1)


class LSARetriever(Retriever):
    """Latent semantic analysis: TF-IDF -> truncated SVD -> cosine similarity.

    A classic dense-vector retriever that needs no pretrained model (numpy only), so the
    offline pipeline still has a semantic, non-exact-match signal to fuse with BM25.
    """
    name = "lsa"

    def __init__(self, chunks, dim: int = 48):
        super().__init__(chunks)
        self.bm = BM25Retriever(chunks)          # reuse vocabulary and IDF
        tfidf = np.log1p(self.bm.tf) * self.bm.idf
        tfidf /= np.linalg.norm(tfidf, axis=1, keepdims=True) + 1e-9
        u, s, vt = np.linalg.svd(tfidf, full_matrices=False)
        self.dim = min(dim, len(s))
        self.proj = vt[: self.dim].T                     # vocab -> latent
        docs = tfidf @ self.proj
        self.vecs = docs / (np.linalg.norm(docs, axis=1, keepdims=True) + 1e-9)

    def scores(self, query):
        q = np.zeros(len(self.bm.vocab), dtype=np.float32)
        for t, n in Counter(tokenize(query)).items():
            if t in self.bm.vocab:
                q[self.bm.vocab[t]] = math.log1p(n) * self.bm.idf[self.bm.vocab[t]]
        if not q.any():
            return np.zeros(len(self.chunks), dtype=np.float32)
        z = q @ self.proj
        return self.vecs @ (z / (np.linalg.norm(z) + 1e-9))


class DenseRetriever(Retriever):
    """Sentence-transformers embeddings (all-MiniLM-L6-v2), cached on disk by corpus hash."""
    name = "dense"

    def __init__(self, chunks, model_name: str = EMBED_MODEL):
        super().__init__(chunks)
        from sentence_transformers import SentenceTransformer   # optional dependency
        self.model = SentenceTransformer(model_name)
        texts = [c.indexed_text for c in chunks]
        key = hashlib.sha1((model_name + "\0".join(texts)).encode()).hexdigest()[:16]
        cache = CACHE_DIR / f"emb_{key}.npy"
        if cache.exists():
            self.vecs = np.load(cache)
        else:
            self.vecs = np.asarray(self.model.encode(texts, normalize_embeddings=True))
            CACHE_DIR.mkdir(exist_ok=True)
            np.save(cache, self.vecs)

    def scores(self, query):
        q = self.model.encode([query], normalize_embeddings=True)[0]
        return self.vecs @ q


class HybridRetriever(Retriever):
    """Reciprocal rank fusion: score = sum over retrievers of 1 / (k_rrf + rank)."""

    def __init__(self, chunks, parts: list[Retriever], k_rrf: int = 60):
        super().__init__(chunks)
        self.parts, self.k_rrf = parts, k_rrf
        self.name = "hybrid(" + "+".join(p.name for p in parts) + ")"

    def scores(self, query):
        fused = np.zeros(len(self.chunks))
        for p in self.parts:
            ranks = np.empty(len(self.chunks))
            ranks[np.argsort(-p.scores(query), kind="stable")] = np.arange(1, len(self.chunks) + 1)
            fused += 1.0 / (self.k_rrf + ranks)
        return fused


def dense_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False


def make_retriever(name: str, chunks: list[Chunk]) -> Retriever:
    if name == "bm25":
        return BM25Retriever(chunks)
    if name == "lsa":
        return LSARetriever(chunks)
    if name == "dense":
        return DenseRetriever(chunks)
    if name == "hybrid":                       # best available semantic partner for BM25
        partner = DenseRetriever(chunks) if dense_available() else LSARetriever(chunks)
        return HybridRetriever(chunks, [BM25Retriever(chunks), partner])
    if name.startswith("hybrid-"):             # e.g. hybrid-lsa, hybrid-dense
        return HybridRetriever(chunks, [BM25Retriever(chunks), make_retriever(name[7:], chunks)])
    raise ValueError(f"unknown retriever {name!r}")


class Index:
    """Backward-compatible wrapper: Index().search(q, k) as in the first version."""

    def __init__(self, doc_dir=DOC_DIR, retriever: str = "hybrid", chunking: str = "markdown"):
        self.chunks = load_chunks(doc_dir, chunking)
        self.retriever = make_retriever(retriever, self.chunks)
        self.bm25 = (self.retriever if isinstance(self.retriever, BM25Retriever)
                     else BM25Retriever(self.chunks))

    def search(self, query: str, k: int = 3) -> list[Hit]:
        return self.retriever.search(query, k)


# --------------------------------------------------------------------------- generation
PROMPTS = {
    "baseline": (
        "Answer the question using ONLY the provided context. "
        "Cite the chunk ids you used in square brackets, like [spec.md#2]. "
        f"If the context does not contain the answer, reply exactly: {REFUSAL}"
    ),
}
PROMPTS["concise"] = PROMPTS["baseline"] + " Be concise: one or two sentences."
SYSTEM = PROMPTS["baseline"]          # kept for backward compatibility

_CITE_RE = re.compile(r"\[([^\[\]]+)\]")


def parse_citations(text: str) -> set[str]:
    """Extract chunk ids from [a.md#1] and [a.md#1, b.md#2] style citations."""
    out = set()
    for group in _CITE_RE.findall(text):
        for part in group.split(","):
            part = part.strip()
            if re.fullmatch(r"[\w.\-]+#\d+", part):
                out.add(part)
    return out


def is_refusal(text: str) -> bool:
    t = text.lower().replace("’", "'")
    return any(p in t for p in ("don't know", "do not know", "does not contain", "not in the context",
                                "cannot answer", "can't answer", "no information"))


def build_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{h.chunk.id}] ({h.chunk.heading})\n{h.chunk.text}" for h in hits)


class ExtractiveGenerator:
    """Offline, deterministic baseline 'generator'.

    Picks the retrieved sentences that cover the most IDF-weighted question terms and
    returns them verbatim with citations. Refuses when no sentence covers at least
    `min_coverage` of the question's informative terms. No LLM, so it measures what
    retrieval alone makes answerable, and lets CI score answers without an API key.
    """
    name = "extractive"

    def __init__(self, bm25: BM25Retriever, min_coverage: float = 0.4, max_sents: int = 2,
                 heading_weight: float = 0.5):
        self.bm25, self.min_coverage, self.max_sents = bm25, min_coverage, max_sents
        self.heading_weight = heading_weight

    def __call__(self, question: str, hits: list[Hit], system: str | None = None) -> str:
        q_terms = set(tokenize(question))
        weight = {t: self.bm25.idf_of(t) for t in q_terms}
        total = sum(weight.values()) or 1.0
        cands = []
        for rank, h in enumerate(hits):
            # Terms in the section heading count at reduced weight: "divide" in
            # "M extension: multiply and divide" is context for every sentence below it.
            in_heading = q_terms & set(tokenize(h.chunk.heading))
            for s in split_sentences(h.chunk.text):
                in_sent = q_terms & set(tokenize(s))
                cov = (sum(weight[t] for t in in_sent)
                       + self.heading_weight * sum(weight[t] for t in in_heading - in_sent)) / total
                cands.append((cov, -rank, s, h.chunk.id))
        cands.sort(key=lambda c: (c[0], c[1]), reverse=True)
        if not cands or cands[0][0] < self.min_coverage:
            return REFUSAL
        best = cands[0][0]
        picked = [c for c in cands[: self.max_sents] if c[0] >= max(self.min_coverage, 0.6 * best)]
        return " ".join(f"{s} [{cid}]" for _, _, s, cid in picked)


class OpenAIGenerator:
    name = "openai"

    def __init__(self, model: str = OPENAI_MODEL):
        from openai import OpenAI            # optional dependency
        self.client, self.model = OpenAI(), model

    def __call__(self, question, hits, system=SYSTEM):
        resp = self.client.chat.completions.create(
            model=self.model, temperature=0,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": f"Context:\n{build_context(hits)}\n\nQuestion: {question}"}])
        return resp.choices[0].message.content


class AnthropicGenerator:
    name = "anthropic"

    def __init__(self, model: str = ANTHROPIC_MODEL):
        import anthropic                     # optional dependency
        self.client, self.model = anthropic.Anthropic(), model

    def __call__(self, question, hits, system=SYSTEM):
        resp = self.client.messages.create(
            model=self.model, max_tokens=400, temperature=0, system=system,
            messages=[{"role": "user", "content": f"Context:\n{build_context(hits)}\n\nQuestion: {question}"}])
        return "".join(b.text for b in resp.content if b.type == "text")


def make_generator(name: str, index: Index, **kw):
    if name == "extractive":
        return ExtractiveGenerator(index.bm25, **kw)
    if name == "openai":
        return OpenAIGenerator()
    if name == "anthropic":
        return AnthropicGenerator()
    raise ValueError(f"unknown generator {name!r}")


def answer(index: Index, question: str, k: int = 3, system: str = SYSTEM, generator=None) -> dict:
    hits = index.search(question, k)
    gen = generator or make_generator("extractive", index)
    text = gen(question, hits, system)
    return {"answer": text, "hits": hits, "cited": parse_citations(text), "refused": is_refusal(text)}


def main():
    ap = argparse.ArgumentParser(description="Ask the notes a question.")
    ap.add_argument("question", nargs="*", default=["What does MULH do?"])
    ap.add_argument("-k", type=int, default=3)
    ap.add_argument("--retriever", default="hybrid", help="bm25 | lsa | dense | hybrid | hybrid-lsa | hybrid-dense")
    ap.add_argument("--generator", default="extractive", help="extractive | openai | anthropic")
    ap.add_argument("--chunking", default="markdown", choices=["markdown", "fixed"])
    args = ap.parse_args()

    idx = Index(retriever=args.retriever, chunking=args.chunking)
    out = answer(idx, " ".join(args.question), args.k, generator=make_generator(args.generator, idx))
    print(out["answer"])
    print(f"\nRetrieved ({idx.retriever.name}):")
    for h in out["hits"]:
        print(f"  {h.score:7.3f}  {h.chunk.id:32s} {h.chunk.heading}")


if __name__ == "__main__":
    main()
