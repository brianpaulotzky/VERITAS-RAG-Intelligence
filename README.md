# VERITAS — RAG Intelligence & Evaluation

**[Live dashboard](https://brianpaulotzky.github.io/VERITAS-RAG-Intelligence/)**

Compare TF-IDF, BM25, MiniLM and hybrid reciprocal rank fusion on 500 deterministic SQuAD 1.1 validation questions against all unique validation paragraphs. Report Recall@1/5/10, MRR@10, nDCG@10 and batch retrieval latency. One annotated paragraph per question; other relevant paragraphs may be unlabeled. Pretrained encoder may have seen SQuAD. No tuning on evaluation questions. See Phases 2 and 3 for answer-generation experiments.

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

[Evaluation run](https://github.com/brianpaulotzky/VERITAS-RAG-Intelligence/actions/runs/50894700662). FLAN-T5-small, deterministic greedy decoding, 100 SQuAD validation questions (seed 43), five conditions: closed book, BM25 top-1, MiniLM top-1, hybrid RRF top-1, oracle paragraph. Report exact match and token F1 against all references, abstention, lexical support among non-abstaining context-conditioned answers, source recall and generation-only batch latency. Lexical support is not entailment or a hallucination rate. Context may be truncated at 512 tokens; support currently checks the full source paragraph. The sample may overlap the retrieval benchmark; Phase 3 independently validates retrieval, not QA. Results verified.

| Condition | Exact match | F1 | Lexical support | Source recall@1 | Generation ms/query |
|---|---:|---:|---:|---:|---:|
| Closed book | .00 | .0339 | N/A | N/A | 71.588 |
| BM25 | .53 | .5959 | .95 | .75 | 167.296 |
| MiniLM | .36 | .4238 | .96 | .57 | 188.766 |
| Hybrid RRF | .47 | .5386 | .98 | .72 | 177.552 |
| Oracle | .68 | .7492 | 1.00 | 1.00 | 177.436 |

BM25 leads practical top-1 QA; hybrid leads prior Recall@10. Oracle exposes generation limitations. High lexical support does not establish correctness. Closed book abstained once; other conditions never abstained. Next: top-k context ablation, visible-context support, paired uncertainty, independent dataset. [Raw evaluation artifact](https://github.com/brianpaulotzky/VERITAS-RAG-Intelligence/actions/runs/50894700662/artifacts/17477354616).


## Phase 3 — Context budget and independent validation

[Successful run](https://github.com/brianpaulotzky/VERITAS-RAG-Intelligence/actions/runs/50895843237) · [Raw artifact](https://github.com/brianpaulotzky/VERITAS-RAG-Intelligence/actions/runs/50895843237/artifacts/17479867500) · [Durable metric snapshot](results/verified_benchmarks.json).

800 generations on the same 100 seed-43 SQuAD questions, two retrievers and four k values. The 512-token budget preserves question and instruction tokens, allocating the remaining tokens equally across retrieved paragraphs. This tests context allocation and depth jointly. Phase 2 and 3 top-1 prompt encoding differs. Support is normalized token-boundary substring matching within individual visible passages, not entailment. Source recall refers to retrieved paragraphs before truncation. No abstentions; support denominators are 100 for each condition.

| Retriever | k | Exact | F1 | Source recall | Visible lexical support | Generation ms/query |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 1 | 0.52 | 0.5832 | 0.75 | 0.95 | 138.1 |
| BM25 | 3 | 0.48 | 0.5639 | 0.85 | 1.00 | 253.7 |
| BM25 | 5 | 0.38 | 0.4655 | 0.87 | 0.96 | 257.6 |
| BM25 | 10 | 0.25 | 0.3217 | 0.93 | 0.96 | 261.5 |
| Hybrid RRF | 1 | 0.46 | 0.5258 | 0.72 | 0.98 | 149.9 |
| Hybrid RRF | 3 | 0.49 | 0.5659 | 0.85 | 0.98 | 266.6 |
| Hybrid RRF | 5 | 0.36 | 0.4839 | 0.89 | 0.96 | 254.7 |
| Hybrid RRF | 10 | 0.24 | 0.3211 | 0.94 | 0.93 | 255.6 |

BM25 top-1 leads exact match (52%) and generation latency (138 ms/query). Hybrid improves from 46% at k=1 to 49% at k=3, but both degrade at k=5 and k=10 despite higher source recall. Equal truncation can discard answer-bearing spans; distractors may also contribute. These are descriptive results, not statistically established differences. The tokenizer warns when encoding long raw paragraphs before slicing; the code budgets the actual model inputs to at most 512 tokens.

### BEIR SciFact test (independent retrieval)

300 labeled test claims, 5,183 scientific abstracts. Binary relevance, macro-averaged metrics; no additional tuning.

| Retriever | Recall@10 | nDCG@10 | MRR@10 |
|---|---:|---:|---:|
| BM25 | 0.7740 | 0.6519 | 0.6186 |
| MiniLM | 0.7833 | 0.6451 | 0.6047 |
| Hybrid RRF | 0.8159 | 0.6833 | 0.6461 |

Hybrid leads all three metrics, with Recall@10 +3.26 percentage points over MiniLM and +4.19 over BM25. This supports cross-dataset retrieval robustness but not external answer-generation accuracy. Pretraining exposure is unknown. No paired confidence intervals yet. Next: reranking, answer-aware allocation, paired bootstrap, and an untouched QA test set.
