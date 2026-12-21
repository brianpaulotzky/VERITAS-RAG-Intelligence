# VERITAS — RAG Intelligence & Evaluation

Compare TF-IDF, BM25, MiniLM and hybrid reciprocal rank fusion on 500 deterministic SQuAD 1.1 validation questions against all unique validation paragraphs. Report Recall@1/5/10, MRR@10, nDCG@10 and batch retrieval latency. One annotated paragraph per question; other relevant paragraphs may be unlabeled. Pretrained encoder may have seen SQuAD. No tuning on evaluation questions. No answer-generation claims yet.

Source: https://rajpurkar.github.io/SQuAD-explorer/ (CC BY-SA 4.0).

Run `pip install -r requirements.txt && python benchmark.py`. Results pending CI.
