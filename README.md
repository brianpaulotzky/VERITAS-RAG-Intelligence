# VERITAS — RAG Intelligence & Evaluation

**[Live dashboard](https://brianpaulotzky.github.io/VERITAS-RAG-Intelligence/)**

Compare TF-IDF, BM25, MiniLM and hybrid reciprocal rank fusion on 500 deterministic SQuAD 1.1 validation questions against all unique validation paragraphs. Report Recall@1/5/10, MRR@10, nDCG@10 and batch retrieval latency. One annotated paragraph per question; other relevant paragraphs may be unlabeled. Pretrained encoder may have seen SQuAD. No tuning on evaluation questions. No answer-generation claims yet.

Source: https://rajpurkar.github.io/SQuAD-explorer/ (CC BY-SA 4.0).

Run `pip install -r requirements.txt && python benchmark.py`. Results verified in [run 50893235457](https://github.com/brianpaulotzky/VERITAS-RAG-Intelligence/actions/runs/50893235457).

| Model | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | Batch ms/query |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF | .742 | .898 | .932 | .8106 | .8402 | .169 |
| BM25 | .740 | .910 | .928 | .8135 | .8419 | 3.136 |
| MiniLM | .644 | .862 | .918 | .7375 | .7814 | 2.553 |
| Hybrid RRF | .722 | .938 | .968 | .8147 | .8526 | 5.962 |

2067 unique paragraphs; 500 questions. Hybrid improves Recall@10 by 5 percentage points over MiniLM but TF-IDF leads Recall@1 and latency. Timings exclude index construction/model loading and are batch averages, not online latency. No significance test yet. Retrieval success does not establish answer accuracy.


## Phase 2 — Answer generation

[Evaluation run](https://github.com/brianpaulotzky/VERITAS-RAG-Intelligence/actions/runs/50894700662). FLAN-T5-small, deterministic greedy decoding, 100 SQuAD validation questions (seed 43), five conditions: closed book, BM25 top-1, MiniLM top-1, hybrid RRF top-1, oracle paragraph. Report exact match and token F1 against all references, abstention, lexical support among non-abstaining context-conditioned answers, source recall and generation-only batch latency. Lexical support is not entailment or a hallucination rate. Context may be truncated at 512 tokens; support currently checks the full source paragraph. The sample may overlap the retrieval benchmark; no independent external validation yet. Results verified.

| Condition | Exact match | F1 | Lexical support | Source recall@1 | Generation ms/query |
|---|---:|---:|---:|---:|---:|
| Closed book | .00 | .0339 | N/A | N/A | 71.588 |
| BM25 | .53 | .5959 | .95 | .75 | 167.296 |
| MiniLM | .36 | .4238 | .96 | .57 | 188.766 |
| Hybrid RRF | .47 | .5386 | .98 | .72 | 177.552 |
| Oracle | .68 | .7492 | 1.00 | 1.00 | 177.436 |

BM25 leads practical top-1 QA; hybrid leads prior Recall@10. Oracle exposes generation limitations. High lexical support does not establish correctness. Closed book abstained once; other conditions never abstained. Next: top-k context ablation, visible-context support, paired uncertainty, independent dataset. [Raw evaluation artifact](https://github.com/brianpaulotzky/VERITAS-RAG-Intelligence/actions/runs/50894700662/artifacts/17477354616).
