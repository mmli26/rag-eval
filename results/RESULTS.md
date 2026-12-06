# RAG evaluation results

38 answerable + 5 unanswerable questions, k=3. Chunks: markdown=42, fixed=31.

| chunking | retriever | generator | prompt | hit@1 | hit@k | mrr | evidence@k | hit@k[lookup] | hit@k[paraphrase] | answer_acc | answer_acc[lookup] | answer_acc[paraphrase] | citation_valid | citation_correct | refusal_acc | false_refusal | ms_per_query |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| markdown | bm25 | extractive | - | 0.97 | 1.00 | 0.98 | 1.00 | 1.00 | 1.00 | 0.79 | 0.89 | 0.50 | 1.00 | 0.97 | 0.80 | 0.13 | 0.1 |
| markdown | lsa | extractive | - | 0.95 | 0.97 | 0.96 | 0.97 | 0.96 | 1.00 | 0.79 | 0.89 | 0.50 | 1.00 | 0.97 | 0.80 | 0.13 | 0.2 |
| markdown | hybrid-lsa | extractive | - | 0.95 | 1.00 | 0.97 | 1.00 | 1.00 | 1.00 | 0.79 | 0.89 | 0.50 | 1.00 | 0.97 | 0.80 | 0.13 | 0.2 |
| fixed | bm25 | extractive | - | 0.97 | 1.00 | 0.98 | 0.97 | 1.00 | 1.00 | 0.82 | 0.89 | 0.60 | 1.00 | 1.00 | 0.80 | 0.11 | 0.2 |
| fixed | lsa | extractive | - | 0.97 | 0.97 | 0.97 | 0.97 | 0.96 | 1.00 | 0.82 | 0.89 | 0.60 | 1.00 | 0.97 | 0.80 | 0.11 | 0.2 |
| fixed | hybrid-lsa | extractive | - | 0.97 | 0.97 | 0.97 | 0.97 | 0.96 | 1.00 | 0.82 | 0.89 | 0.60 | 1.00 | 1.00 | 0.80 | 0.11 | 0.2 |
