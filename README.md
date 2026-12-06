# RAG Assistant with Evaluation Harness

A small retrieval-augmented generation (RAG) pipeline over technical notes (computer
architecture, STM32/Cortex-M, CMake, linker scripts, PID control, gem5), plus an evaluation
harness that scores retrieval, answers, citations and refusals in CI.

The whole pipeline, including answer scoring, runs **offline on numpy alone**. Neural
embeddings and LLM generation are optional add-ons, measured whenever they are available.

## How it works

    docs/*.md --chunk--> 42 chunks --retrieve top-k--> context --generate--> answer [doc.md#3]

1. **Chunking** (`chunk_markdown`): split on headings, then pack whole sentences into chunks of
   about 90 words with a one-sentence overlap. Each chunk keeps its heading path
   ("Cache memory > Write policies"), which is indexed with it. The baseline
   `chunk_fixed` (120-word windows) is kept for comparison.
2. **Retrieval**, with interchangeable retrievers:
   - `bm25`: Okapi BM25 over stemmed tokens (numpy implementation)
   - `lsa`: TF-IDF → truncated SVD → cosine. Dense vectors with no pretrained model.
   - `dense`: sentence-transformers `all-MiniLM-L6-v2`, embeddings cached on disk (optional)
   - `hybrid-*`: reciprocal rank fusion of BM25 with `lsa` or `dense`
3. **Generation**, with citations of chunk ids and a fixed refusal string when the context lacks the answer:
   - `extractive`: deterministic, no LLM. Picks the retrieved sentences that cover the
     most IDF-weighted question terms, and refuses below a coverage threshold.
   - `openai` / `anthropic`: chat models with two prompt variants (`baseline`, `concise`)

## Evaluation (`eval.py`)
`questions.json` holds 38 answerable questions (28 direct lookups and 10 paraphrases with little
word overlap) and 5 unanswerable ones, including near-misses like "How many floating-point
registers does the RISC-V **D** extension add?" when the notes only cover the M extension.

| Metric | Meaning |
|---|---|
| hit@1, hit@k, MRR | gold source document among the top-k chunks |
| evidence@k | a retrieved chunk actually contains the answer keywords (passage-level, stricter) |
| answer_acc | all required keywords appear in a non-refused answer (also split lookup/paraphrase) |
| citation_valid / citation_correct | answer cites only retrieved chunks / only chunks of the gold document |
| refusal_acc / false_refusal | unanswerable questions refused / answerable questions wrongly refused |

`eval.py` evaluates every chunking × retriever × generator × prompt combination, writes
`results/RESULTS.md` and `results/eval_results.json` (including per-question failures), and
**exits non-zero** if the gated configuration drops below its thresholds
(hit@k ≥ 0.85, MRR ≥ 0.75, answer_acc ≥ 0.70, citation_valid ≥ 0.90, refusal_acc ≥ 0.60).

## Run

    pip install -r requirements.txt
    python -m pytest -q                          # 23 unit tests
    python eval.py --sweep                       # offline eval + refusal-threshold sweep
    python rag.py "Why can't forwarding fix a load-use hazard?"

    pip install -r requirements-dense.txt        # + all-MiniLM-L6-v2 (Hugging Face download)
    python eval.py --retrievers bm25,lsa,dense,hybrid-lsa,hybrid-dense

    pip install -r requirements-llm.txt
    export OPENAI_API_KEY=...  ANTHROPIC_API_KEY=...
    python eval.py --retrievers hybrid-lsa --chunking markdown --generators extractive,openai,anthropic
    python rag.py --generator anthropic "What BRR value gives 115200 baud at 84 MHz?"

    docker build -t rag-eval . && docker run --rm rag-eval

CI (`.github/workflows/eval.yml`) has three jobs: unit tests plus the offline eval on every push;
a dense-retrieval job; and an LLM job that runs only when the `RUN_LLM_EVAL` variable and API-key secrets are set.

## Results (offline configuration, k = 3)

| chunking | retriever | hit@1 | MRR | evidence@k | answer_acc (lookup / paraphrase) | citation valid / correct | refusal_acc | false refusal |
|---|---|---|---|---|---|---|---|---|
| markdown | bm25 | 0.97 | 0.98 | 1.00 | 0.79 (0.89 / 0.50) | 1.00 / 0.97 | 0.80 | 0.13 |
| markdown | lsa | 0.95 | 0.96 | 0.97 | 0.79 (0.89 / 0.50) | 1.00 / 0.97 | 0.80 | 0.13 |
| markdown | hybrid-lsa | 0.95 | 0.97 | 1.00 | 0.79 (0.89 / 0.50) | 1.00 / 0.97 | 0.80 | 0.13 |
| fixed | bm25 | 0.97 | 0.98 | 0.97 | 0.82 (0.89 / 0.60) | 1.00 / 1.00 | 0.80 | 0.11 |
| fixed | hybrid-lsa | 0.97 | 0.97 | 0.97 | 0.82 (0.89 / 0.60) | 1.00 / 1.00 | 0.80 | 0.11 |

Full table: [results/RESULTS.md](results/RESULTS.md). The dense (MiniLM) and LLM rows are
**not measured here**: Hugging Face and the OpenAI API were unreachable from the
environment these results came from. Run the commands above, or the CI jobs, to fill them in.

Refusal threshold sweep for the extractive answerer (markdown / hybrid-lsa):

| min_coverage | 0.2 | 0.3 | **0.4** | 0.5 | 0.6 | 0.7 |
|---|---|---|---|---|---|---|
| answer_acc | 0.84 | 0.82 | **0.79** | 0.74 | 0.58 | 0.47 |
| false_refusal | 0.00 | 0.03 | **0.13** | 0.21 | 0.37 | 0.50 |
| refusal_acc | 0.40 | 0.60 | **0.80** | 0.80 | 1.00 | 1.00 |

0.4 is the default because it beats the original 0.5 on all three metrics.

## What the numbers say
- **Retrieval is not the bottleneck on this corpus.** The ten notes have distinctive
  vocabulary, so BM25 already finds the right document in the top 3 for every question,
  paraphrases included. LSA is slightly *worse* than BM25 alone: a 42-chunk corpus is too small
  to learn good latent topics. This corpus does not distinguish the retrievers; a larger corpus
  with overlapping topics is needed for that (see next steps).
- **The answer step is the bottleneck, especially for paraphrases** (0.50 vs 0.89 for
  lookups). Lexical sentence selection fails when the question shares no words with the
  answer ("collide even though there is empty space" vs "conflict misses"), and on list
  answers that span sentences ("the three Cs"). This is the gap an LLM generator is meant to close,
  and the harness is ready to measure it.
- **Refusals trade off against coverage.** No single threshold refuses all 5 unanswerable
  questions without also refusing real ones. The near-miss "RISC-V D extension" question is
  answered with a sentence about the M extension at every threshold below 0.6.
- **Markdown vs fixed chunking** is a wash at this corpus size (0.79 vs 0.82 answer
  accuracy, within one or two questions). The fixed windows are larger, which helps
  multi-sentence answers.

## Bugs found while building the harness
- The suffix stripper turned "writes" into "writ" but left "write" alone, so "What does MULH
  write?" was refused. The stemmer now normalises both forms, and a unit test covers it.
- Scoring sentences without their section heading missed context words: "divide" appears
  in the heading "M extension: multiply and divide", not in the sentence that answers.
  Heading terms now count at half weight.
- Citation validity first counted refusals as invalid citations, double-penalising them. It is
  now computed over answers actually given, and refusals are tracked separately.

## Limitations / next steps
- The refusal threshold was chosen on the same 43 questions it is reported on, with no held-out
  split. A larger question set with a dev/test split is the next step.
- Grow the corpus, e.g. by indexing the READMEs and docs of the other projects in this folder.
  Overlapping topics will make retrieval differences measurable.
- Fill in the dense and LLM rows. Add a cross-encoder reranker and an LLM-as-judge faithfulness
  score next to keyword accuracy.
