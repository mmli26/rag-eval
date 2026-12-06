"""Unit tests for the RAG pipeline (offline: numpy only)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import rag  # noqa: E402
from rag import (REFUSAL, BM25Retriever, Chunk, ExtractiveGenerator, HybridRetriever, Index,  # noqa: E402
                 LSARetriever, answer, chunk_fixed, chunk_markdown, is_refusal, load_chunks,
                 parse_citations, split_sentences, stem, tokenize)


# ---------------------------------------------------------------- text processing
def test_stem_matches_inflections():
    assert stem("writes") == stem("write")
    assert stem("misses") == stem("miss")
    assert stem("stored") == stem("store")
    assert stem("caches") == stem("cache")
    assert stem("entries") == "entry"
    assert stem("bus") == "bus"          # short words untouched


def test_tokenize_keeps_technical_tokens():
    toks = tokenize("The multiply-accumulate unit writes 0x2D9 to stats.txt on RISC-V.")
    assert stem("multiply-accumulate") in toks      # hyphenated term kept as one token
    assert "0x2d9" in toks
    assert "stats.txt" in toks
    assert "risc-v" in toks
    assert "the" not in toks             # stopword


def test_split_sentences():
    assert split_sentences("One. Two! Three? 4 is a number.") == ["One.", "Two!", "Three?", "4 is a number."]
    assert split_sentences("Uses x0, e.g. for NOPs") == ["Uses x0, e.g. for NOPs"]


# ---------------------------------------------------------------- chunking
def test_chunk_fixed_overlap():
    words = [f"w{i}" for i in range(250)]
    chunks = chunk_fixed(" ".join(words), size=100, overlap=20)
    assert chunks[0].split()[-20:] == chunks[1].split()[:20]
    assert set(" ".join(chunks).split()) == set(words)   # nothing lost


def test_chunk_markdown_respects_headings_and_sentences():
    md = "# Title\n\n## A\nFirst sentence here. Second one.\n\n## B\nOther section text."
    parts = chunk_markdown(md, max_words=100)
    assert parts == [("Title > A", "First sentence here. Second one."), ("Title > B", "Other section text.")]


def test_chunk_markdown_packs_and_overlaps():
    sents = " ".join(f"Sentence number {i} has five words." for i in range(10))
    parts = chunk_markdown(f"# T\n{sents}", max_words=12, overlap_sents=1)
    assert len(parts) > 1
    assert all(len(text.split()) <= 12 for _, text in parts)
    first_last = split_sentences(parts[0][1])[-1]
    assert parts[1][1].startswith(first_last)      # one-sentence overlap


def test_corpus_chunks_have_unique_ids_and_headings():
    chunks = load_chunks()
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(c.heading for c in chunks)
    assert len({c.source for c in chunks}) == len(list((ROOT / "docs").glob("*.md")))


# ---------------------------------------------------------------- retrieval
TOY = [Chunk("a.md#0", "a.md", "Cats", "Cats purr and chase mice."),
       Chunk("b.md#0", "b.md", "Dogs", "Dogs bark and fetch sticks."),
       Chunk("c.md#0", "c.md", "Birds", "Birds sing and build nests.")]


def test_bm25_ranks_exact_match_first():
    r = BM25Retriever(TOY)
    assert r.search("why do dogs bark", 1)[0].chunk.id == "b.md#0"
    assert not r.scores("quantum chromodynamics").any()      # unknown terms -> zero


def test_bm25_idf_orders_rare_terms_higher():
    r = BM25Retriever(TOY + [Chunk("d.md#0", "d.md", "", "Dogs and cats and birds.")])
    assert r.idf_of("purr") > r.idf_of("dog")


def test_lsa_and_hybrid_return_k_results():
    for r in (LSARetriever(TOY), HybridRetriever(TOY, [BM25Retriever(TOY), LSARetriever(TOY)])):
        hits = r.search("cats chase mice", 2)
        assert len(hits) == 2 and hits[0].chunk.id == "a.md#0"


def test_rrf_fusion_math():
    class Fixed(rag.Retriever):
        def __init__(self, chunks, s):
            super().__init__(chunks)
            self.s = np.array(s, dtype=float)
            self.name = "fixed"

        def scores(self, q):
            return self.s

    h = HybridRetriever(TOY, [Fixed(TOY, [3, 2, 1]), Fixed(TOY, [1, 3, 2])], k_rrf=60)
    s = h.scores("x")
    # ranks: chunk a -> 1 and 3, b -> 2 and 1, c -> 3 and 2
    assert s == pytest.approx([1 / 61 + 1 / 63, 1 / 62 + 1 / 61, 1 / 63 + 1 / 62])
    assert h.search("x", 1)[0].chunk.id == "b.md#0"


def test_index_backward_compatible_dict_access():
    hit = Index(retriever="bm25").search("What does MULH write?", 1)[0]
    assert hit["source"] == "riscv_notes.md" and hit["id"].startswith("riscv_notes.md#")


# ---------------------------------------------------------------- generation helpers
def test_parse_citations():
    text = "Foo [a.md#1]. Bar [b.md#2, c_d.md#10] and [not a citation] [x#y]."
    assert parse_citations(text) == {"a.md#1", "b.md#2", "c_d.md#10"}


@pytest.mark.parametrize("text,expected", [
    (REFUSAL, True), ("I do not know.", True), ("The context does not contain that.", True),
    ("I don’t know", True), ("MULH writes the upper 32 bits [r.md#1]", False)])
def test_is_refusal(text, expected):
    assert is_refusal(text) is expected


def test_extractive_answers_with_valid_citation():
    idx = Index(retriever="bm25")
    out = answer(idx, "What does the MULH instruction write?", 3)
    assert "upper 32 bits" in out["answer"]
    assert out["cited"] and out["cited"] <= {h.chunk.id for h in out["hits"]}
    assert not out["refused"]


def test_extractive_refuses_off_topic():
    idx = Index(retriever="bm25")
    out = answer(idx, "What is the boiling point of ethanol?", 3)
    assert out["refused"] and out["answer"] == REFUSAL and not out["cited"]


def test_extractive_threshold_monotonic():
    idx = Index(retriever="bm25")
    q = "What happens when you divide by zero in RISC-V?"
    hits = idx.search(q, 3)
    lenient = ExtractiveGenerator(idx.bm25, min_coverage=0.0)(q, hits)
    strict = ExtractiveGenerator(idx.bm25, min_coverage=1.01)(q, hits)
    assert not is_refusal(lenient) and is_refusal(strict)


# ---------------------------------------------------------------- dataset sanity
def test_questions_file_is_consistent():
    qs = json.loads((ROOT / "questions.json").read_text())
    ids = [q["id"] for q in qs]
    assert len(ids) == len(set(ids))
    docs = {p.name for p in (ROOT / "docs").glob("*.md")}
    for q in qs:
        if q["source"]:
            assert q["source"] in docs
            text = (ROOT / "docs" / q["source"]).read_text().lower()
            for kw in q["keywords"]:          # gold keywords must exist in the gold doc
                assert kw.lower() in text, (q["id"], kw)
        else:
            assert q["type"] == "unanswerable" and not q["keywords"]


# ---------------------------------------------------------------- eval harness with a fake LLM
def test_evaluate_with_fake_llm_generator():
    """An LLM-shaped generator (system prompt in, cited text out) plugs into the harness."""
    import eval as harness

    calls = []

    def fake_llm(question, hits, system):
        calls.append(system)
        if "ethanol" in question:
            return REFUSAL
        return f"Answer drawn from context [{hits[0].chunk.id}]"

    qs = [{"id": "q1", "question": "What does the MULH instruction write?", "source": "riscv_notes.md",
           "keywords": ["context"], "type": "lookup"},
          {"id": "q2", "question": "What is the boiling point of ethanol?", "source": None,
           "keywords": [], "type": "unanswerable"}]
    m = harness.evaluate(Index(retriever="bm25"), qs, 3, fake_llm, rag.PROMPTS["concise"])
    assert m["answer_acc"] == 1.0 and m["citation_valid"] == 1.0 and m["citation_correct"] == 1.0
    assert m["refusal_acc"] == 1.0 and m["false_refusal"] == 0.0
    assert calls and all("concise" in s.lower() for s in calls)
