import json, re, random, time, urllib.request, hashlib
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
raw=urllib.request.urlopen("https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json",timeout=90).read()
docs=[]; ids={}; queries=[]
for article in json.loads(raw)["data"]:
    for p in article["paragraphs"]:
        c=p["context"]
        if c not in ids:
            ids[c]=len(docs); docs.append(c)
        queries.extend((q["question"],ids[c]) for q in p["qas"])
sample=random.Random(42).sample(queries,500)
questions=[q for q,_ in sample]
truth=np.array([i for _,i in sample])
def tokens(s): return re.findall(r"\w+",s.lower())
def rank(scores): return np.argsort(-scores,axis=1,kind="stable")
def evaluate(order,seconds):
    hit=order[:,:10]==truth[:,None]
    return {**{f"recall@{k}":float(hit[:,:k].any(axis=1).mean()) for k in (1,5,10)},"mrr@10":float((hit/np.arange(1,11)).sum(axis=1).mean()),"ndcg@10":float((hit/np.log2(np.arange(2,12))).sum(axis=1).mean()),"batch_query_ms_per_question":seconds*1000/len(sample)}
v=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)
x=v.fit_transform(docs)
t=time.perf_counter(); a=rank((v.transform(questions)@x.T).toarray()); ta=time.perf_counter()-t
bm=BM25Okapi([tokens(d) for d in docs])
t=time.perf_counter(); b=rank(np.array([bm.get_scores(tokens(q)) for q in questions])); tb=time.perf_counter()-t
model=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",device="cpu")
emb=model.encode(docs,normalize_embeddings=True,batch_size=32)
t=time.perf_counter(); c=rank(model.encode(questions,normalize_embeddings=True,batch_size=32)@emb.T); tc=time.perf_counter()-t
t=time.perf_counter(); h=rank(1/(60+np.argsort(b,axis=1)+1)+1/(60+np.argsort(c,axis=1)+1)); th=time.perf_counter()-t
out={"dataset":"SQuAD 1.1 dev","sha256":hashlib.sha256(raw).hexdigest(),"documents":len(docs),"queries":len(sample),"seed":42,"models":{n:evaluate(o,s) for n,o,s in [("TF-IDF",a,ta),("BM25",b,tb),("MiniLM",c,tc),("Hybrid RRF",h,tb+tc+th)]}}
Path("artifacts").mkdir(exist_ok=True)
Path("artifacts/metrics.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
