import json, random, re, time, urllib.request, zipfile, io
from pathlib import Path
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from collections import Counter
import string
torch.set_num_threads(2)
def tokens(s): return re.findall(r"\w+",s.lower())
def norm(s): return " ".join(re.sub(r"\b(a|an|the)\b"," ",s.lower().translate(str.maketrans("","",string.punctuation))).split())
def f1(a,b):
    a,b=norm(a).split(),norm(b).split()
    return 2*sum((Counter(a)&Counter(b)).values())/(len(a)+len(b)) if a or b else 1.
def fetch(url): return urllib.request.urlopen(url,timeout=120).read()
enc=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",device="cpu")
def rankings(docs,questions):
    bm=BM25Okapi([tokens(d) for d in docs])
    b=np.argsort(-np.array([bm.get_scores(tokens(q)) for q in questions]),axis=1,kind="stable")
    c=np.argsort(-(enc.encode(questions,normalize_embeddings=True)@enc.encode(docs,normalize_embeddings=True).T),axis=1,kind="stable")
    h=np.argsort(-(1/(60+np.argsort(b,axis=1)+1)+1/(60+np.argsort(c,axis=1)+1)),axis=1,kind="stable")
    return {"BM25":b,"MiniLM":c,"Hybrid RRF":h}
data=json.loads(fetch("https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"))
docs=[]; ids={}; qs=[]
for a in data["data"]:
    for p in a["paragraphs"]:
        c=p["context"]
        if c not in ids: ids[c]=len(docs); docs.append(c)
        qs.extend((q["id"],q["question"],ids[c],[x["text"] for x in q["answers"]]) for q in p["qas"])
sample=random.Random(43).sample(qs,100)
orders=rankings(docs,[q[1] for q in sample])
tok=AutoTokenizer.from_pretrained("google/flan-t5-small")
model=AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small").eval()
rows=[]
for method in ["BM25","Hybrid RRF"]:
    for k in [1,3,5,10]:
        for start in range(0,len(sample),8):
            batch=sample[start:start+8]; inputs=[]; evidence=[]
            for i,(_,q,gold,refs) in enumerate(batch,start):
                prefix=tok.encode("Question: "+q+"\nContext: ",add_special_tokens=False)
                suffix=tok.encode("\nAnswer briefly. If you cannot answer, say UNKNOWN.",add_special_tokens=False)
                budget=511-len(prefix)-len(suffix)
                assert budget>=k
                chunks=[tok.encode(docs[int(j)],add_special_tokens=False)[:budget//k] for j in orders[method][i,:k]]
                visible=[tok.decode(x,skip_special_tokens=True) for x in chunks]
                context=[t for chunk in chunks for t in chunk]
                inputs.append({"input_ids":prefix+context+suffix+[tok.eos_token_id]})
                evidence.append(visible)
            inp=tok.pad(inputs,padding=True,return_tensors="pt")
            t=time.perf_counter()
            with torch.inference_mode(): out=model.generate(**inp,max_new_tokens=32,do_sample=False)
            ms=(time.perf_counter()-t)*1000/len(batch)
            for i,((qid,q,gold,refs),visible,ans) in enumerate(zip(batch,evidence,tok.batch_decode(out,skip_special_tokens=True)),start):
                abstain=norm(ans) in ("unknown","i dont know","")
                support=any((" "+norm(ans)+" ") in (" "+norm(v)+" ") for v in visible) if not abstain else None
                rows.append(dict(method=method,k=k,id=qid,exact=max(float(norm(ans)==norm(r)) for r in refs),f1=max(f1(ans,r) for r in refs),support=support,abstain=abstain,source_recalled=bool(gold in orders[method][i,:k]),generation_ms=ms))
metrics={}
for method in ["BM25","Hybrid RRF"]:
    metrics[method]={}
    for k in [1,3,5,10]:
        g=[r for r in rows if r["method"]==method and r["k"]==k]
        s=[r["support"] for r in g if r["support"] is not None]
        metrics[method][k]={**{x:float(np.mean([r[x] for r in g])) for x in ["exact","f1","abstain","source_recalled","generation_ms"]},"visible_lexical_support":float(np.mean(s)) if s else None,"support_n":len(s)}
Path("artifacts").mkdir(exist_ok=True)
Path("artifacts/topk.json").write_text(json.dumps(metrics,indent=2))
Path("artifacts/topk_predictions.json").write_text(json.dumps(rows))
print(json.dumps(metrics,indent=2))
# Independent retrieval benchmark; all official test queries, binary relevance.
z=zipfile.ZipFile(io.BytesIO(fetch("https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip")))
def read(s): return z.read("scifact/"+s).decode()
corpus=[json.loads(x) for x in read("corpus.jsonl").splitlines()]
queries={x["_id"]:x["text"] for x in map(json.loads,read("queries.jsonl").splitlines())}
rel={}
for line in read("qrels/test.tsv").splitlines()[1:]:
    q,d,s=line.split("\t")
    if int(s)>0: rel.setdefault(q,set()).add(d)
qids=sorted(rel)
docids=[d["_id"] for d in corpus]
assert all(r<=set(docids) for r in rel.values())
orders=rankings([d.get("title","")+" "+d["text"] for d in corpus],[queries[q] for q in qids])
result={}
for name,order in orders.items():
    vals=[]
    for q,rank in zip(qids,order):
        hits=np.array([docids[i] in rel[q] for i in rank[:10]])
        discount=1/np.log2(np.arange(2,12))
        vals.append([hits.sum()/len(rel[q]),(hits*discount).sum()/discount[:min(10,len(rel[q]))].sum(),1/(np.flatnonzero(hits)[0]+1) if hits.any() else 0])
    result[name]=dict(zip(["recall@10","ndcg@10","mrr@10"],np.mean(vals,axis=0).tolist()))
out={"dataset":"BEIR SciFact test","queries":len(qids),"documents":len(corpus),"models":result}
Path("artifacts/scifact.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
