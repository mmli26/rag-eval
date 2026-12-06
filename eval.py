"""Evaluation harness for the RAG pipeline.

Scores every (chunking, retriever, generator, prompt) configuration on questions.json:

  retrieval (answerable questions, by source document)
    hit@1, hit@k, MRR@k         also split by question type (lookup / paraphrase)
  generation
    answer_acc        all required keywords appear in the answer (answerable questions)
    citation_valid    answer cites >= 1 chunk and only chunks that were retrieved (of answers given)
    citation_correct  every cited chunk comes from the gold source document (of answers given)
    refusal_acc       unanswerable questions answered with "I don't know"
    false_refusal     answerable questions wrongly refused

Writes results/eval_results.json and results/RESULTS.md, and exits non-zero if the gated
configuration falls below thresholds, so CI fails on regressions.

    python eval.py                                   # offline: bm25/lsa/hybrid x extractive
    python eval.py --generators extractive,openai    # needs OPENAI_API_KEY
    python eval.py --retrievers bm25,dense,hybrid    # needs sentence-transformers + model download
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from rag import PROMPTS, Index, answer, dense_available, make_generator

HERE = Path(__file__).parent
GATE = {"hit@k": 0.85, "mrr": 0.75, "answer_acc": 0.70, "citation_valid": 0.90, "refusal_acc": 0.60}


def evaluate(index: Index, questions: list[dict], k: int, generator=None, system: str | None = None) -> dict:
    answerable = [q for q in questions if q["source"]]
    unanswerable = [q for q in questions if not q["source"]]
    per_type: dict[str, list[int]] = {}
    ans_type: dict[str, list[int]] = {}
    hit1 = hitk = 0
    rr = 0.0
    ans_ok = cite_valid = cite_correct = false_ref = refused_ok = answered = 0
    failures = []
    t0 = time.perf_counter()

    # Evidence chunks: chunks of the gold document that contain every answer keyword.
    # Stricter than document-level hits: the retriever must find the right *passage*.
    ev_hits = ev_total = 0
    for q in answerable:
        hits = index.search(q["question"], k)
        ranks = [i for i, h in enumerate(hits) if h.chunk.source == q["source"]]
        gold = {c.id for c in index.chunks if c.source == q["source"]
                and all(kw.lower() in c.text.lower() for kw in q["keywords"])}
        if gold:
            ev_total += 1
            ev_hits += any(h.chunk.id in gold for h in hits)
        hit1 += bool(ranks and ranks[0] == 0)
        hitk += bool(ranks)
        rr += 1 / (ranks[0] + 1) if ranks else 0
        per_type.setdefault(q.get("type", "lookup"), []).append(int(bool(ranks)))
        if not ranks:
            failures.append({"id": q["id"], "stage": "retrieval",
                             "got": [h.chunk.id for h in hits]})
        if generator:
            out = answer(index, q["question"], k, system, generator)
            text = out["answer"].lower()
            ok = all(kw.lower() in text for kw in q["keywords"]) and not out["refused"]
            ans_ok += ok
            ans_type.setdefault(q.get("type", "lookup"), []).append(int(ok))
            false_ref += out["refused"]
            if not out["refused"]:          # citation quality is judged on answers given
                answered += 1
                valid_ids = {h.chunk.id for h in out["hits"]}
                cite_valid += bool(out["cited"]) and out["cited"] <= valid_ids
                cite_correct += bool(out["cited"]) and all(c.split("#")[0] == q["source"] for c in out["cited"])
            if not ok:
                failures.append({"id": q["id"], "stage": "answer", "answer": out["answer"][:200]})

    if generator:
        for q in unanswerable:
            out = answer(index, q["question"], k, system, generator)
            refused_ok += out["refused"]
            if not out["refused"]:
                failures.append({"id": q["id"], "stage": "refusal", "answer": out["answer"][:200]})

    n, nu = len(answerable), max(len(unanswerable), 1)
    res = {
        "hit@1": hit1 / n, "hit@k": hitk / n, "mrr": rr / n,
        "evidence@k": ev_hits / max(ev_total, 1), "evidence_n": ev_total,
        **{f"hit@k[{t}]": sum(v) / len(v) for t, v in sorted(per_type.items())},
    }
    if generator:
        res |= {**{f"answer_acc[{t}]": sum(v) / len(v) for t, v in sorted(ans_type.items())}}
        res |= {"answer_acc": ans_ok / n, "citation_valid": cite_valid / max(answered, 1),
                "citation_correct": cite_correct / max(answered, 1), "refusal_acc": refused_ok / nu,
                "false_refusal": false_ref / n}
    res["ms_per_query"] = 1000 * (time.perf_counter() - t0) / (len(questions) if generator else n)
    res["failures"] = failures
    return res


def markdown_report(rows: list[dict], k: int, nq: int, nu: int, nchunks: dict) -> str:
    cols = ["hit@1", "hit@k", "mrr", "evidence@k", "hit@k[lookup]", "hit@k[paraphrase]",
            "answer_acc", "answer_acc[lookup]", "answer_acc[paraphrase]", "citation_valid", "citation_correct", "refusal_acc", "false_refusal", "ms_per_query"]
    lines = [f"# RAG evaluation results\n",
             f"{nq} answerable + {nu} unanswerable questions, k={k}. "
             f"Chunks: " + ", ".join(f"{s}={c}" for s, c in nchunks.items()) + ".\n",
             "| chunking | retriever | generator | prompt | " + " | ".join(cols) + " |",
             "|" + "---|" * (4 + len(cols))]
    for r in rows:
        m = r["metrics"]
        cells = []
        for c in cols:
            v = m.get(c)
            cells.append("–" if v is None else (f"{v:.1f}" if c == "ms_per_query" else f"{v:.2f}"))
        lines.append(f"| {r['chunking']} | {r['retriever']} | {r['generator']} | {r['prompt']} | "
                     + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    offline = "bm25,lsa,hybrid-lsa" + (",dense,hybrid-dense" if dense_available() else "")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retrievers", default=offline)
    ap.add_argument("--generators", default="extractive", help="comma list: extractive, openai, anthropic, none")
    ap.add_argument("--prompts", default="baseline,concise", help="prompt variants for LLM generators")
    ap.add_argument("--chunking", default="markdown,fixed")
    ap.add_argument("-k", type=int, default=3)
    ap.add_argument("--gate", default="markdown/hybrid-lsa/extractive/baseline",
                    help="chunking/retriever/generator/prompt configuration checked against thresholds")
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--generate", action="store_true", help="shortcut for --generators extractive,openai")
    ap.add_argument("--sweep", action="store_true",
                    help="also sweep the extractive refusal threshold (answer vs refusal trade-off)")
    args = ap.parse_args()
    if args.generate:
        args.generators = "extractive,openai"

    questions = json.loads((HERE / "questions.json").read_text())
    rows, nchunks = [], {}
    for chunking in args.chunking.split(","):
        for rname in args.retrievers.split(","):
            try:
                index = Index(retriever=rname, chunking=chunking)
            except Exception as e:                       # e.g. dense model not downloadable
                print(f"skip retriever {rname}: {type(e).__name__}: {e}", file=sys.stderr)
                continue
            nchunks[chunking] = len(index.chunks)
            for gname in args.generators.split(","):
                if gname == "none":
                    rows.append({"chunking": chunking, "retriever": rname, "generator": "none",
                                 "prompt": "-", "metrics": evaluate(index, questions, args.k)})
                    continue
                try:
                    gen = make_generator(gname, index)
                except Exception as e:
                    print(f"skip generator {gname}: {type(e).__name__}: {e}", file=sys.stderr)
                    continue
                prompts = ["baseline"] if gname == "extractive" else args.prompts.split(",")
                for p in prompts:
                    m = evaluate(index, questions, args.k, gen, PROMPTS[p])
                    rows.append({"chunking": chunking, "retriever": rname, "generator": gname,
                                 "prompt": p if gname != "extractive" else "-", "metrics": m})
                    print(f"{chunking:8s} {rname:12s} {gname:10s} {p:8s} "
                          + " ".join(f"{key}={val:.2f}" for key, val in m.items()
                                     if isinstance(val, float) and key != "ms_per_query"))

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    sweep_md = ""
    if args.sweep:
        c, r = args.gate.split("/")[:2]
        index = Index(retriever=r, chunking=c)
        sweep_md = (f"\n## Extractive refusal threshold sweep ({c}/{r})\n\n"
                    "| min_coverage | answer_acc | false_refusal | refusal_acc |\n|---|---|---|---|\n")
        for thr in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            m = evaluate(index, questions, args.k, make_generator("extractive", index, min_coverage=thr))
            sweep_md += f"| {thr:.1f} | {m['answer_acc']:.2f} | {m['false_refusal']:.2f} | {m['refusal_acc']:.2f} |\n"
        print(sweep_md)
    nq = sum(1 for q in questions if q["source"])
    (out / "eval_results.json").write_text(json.dumps({"k": args.k, "rows": rows}, indent=2))
    (out / "RESULTS.md").write_text(markdown_report(rows, args.k, nq, len(questions) - nq, nchunks) + sweep_md)
    print(f"wrote {out / 'RESULTS.md'}")

    c, r, g, p = args.gate.split("/")
    gated = [x for x in rows if (x["chunking"], x["retriever"], x["generator"]) == (c, r, g)
             and (x["prompt"] == p or x["prompt"] == "-")]
    if not gated:
        print(f"gate configuration {args.gate} was not evaluated; not gating")
        return 0
    m = gated[0]["metrics"]
    bad = {key: (round(m[key], 3), thr) for key, thr in GATE.items() if key in m and m[key] < thr}
    print(f"gate {args.gate}: " + ("PASS" if not bad else f"FAIL {bad}"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
