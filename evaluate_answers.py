import json, random, re, string, time, urllib.request
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
torch.set_num_threads(2)
data=json.load(urllib.request.urlopen("https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json",timeout=90))
docs=[]; ids={}; qs=[]
for a in data["data"]:
    for p in a["paragraphs"]:
        c=p["context"]
        if c not in ids: ids[c]=len(docs); docs.append(c)
        qs.extend((q["id"],q["question"],ids[c],[x["text"] for x in q["answers"]]) for q in p["qas"])
sample=random.Random(43).sample(qs,100)
questions=[q[1] for q in sample]
def tokens(s): return re.findall(r"\w+",s.lower())
def norm(s):
    s=s.lower().translate(str.maketrans("","",string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b"," ",s).split())
def f1(a,b):
    a,b=norm(a).split(),norm(b).split()
    if not a or not b: return float(a==b)
    n=sum((Counter(a)&Counter(b)).values())
    return 2*n/(len(a)+len(b))
bm=BM25Okapi([tokens(d) for d in docs])
b=np.argsort(-np.array([bm.get_scores(tokens(q)) for q in questions]),axis=1,kind="stable")
enc=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",device="cpu")
c=np.argsort(-(enc.encode(questions,normalize_embeddings=True)@enc.encode(docs,normalize_embeddings=True).T),axis=1,kind="stable")
h=np.argsort(-(1/(60+np.argsort(b,axis=1)+1)+1/(60+np.argsort(c,axis=1)+1)),axis=1,kind="stable")
name="google/flan-t5-small"
tok=AutoTokenizer.from_pretrained(name)
model=AutoModelForSeq2SeqLM.from_pretrained(name).eval()
rows=[]
for mode,order in [("Closed book",None),("BM25",b),("MiniLM",c),("Hybrid RRF",h),("Oracle",None)]:
    for start in range(0,len(sample),8):
        batch=sample[start:start+8]; prompts=[]; contexts=[]
        for i,(_,q,gold,refs) in enumerate(batch,start):
            idx=gold if mode=="Oracle" else int(order[i,0]) if order is not None else None
            context=docs[idx] if idx is not None else ""
            contexts.append((idx,context))
            prompts.append(f"Question: {q}\nContext: {context}\nAnswer briefly. If you cannot answer, say UNKNOWN." if idx is not None else f"Question: {q}\nAnswer briefly. If you cannot answer, say UNKNOWN.")
        inputs=tok(prompts,return_tensors="pt",padding=True,truncation=True,max_length=512)
        t=time.perf_counter()
        with torch.inference_mode(): output=model.generate(**inputs,max_new_tokens=32,do_sample=False)
        elapsed=(time.perf_counter()-t)*1000/len(batch)
        for (qid,q,gold,refs),(idx,context),ans in zip(batch,contexts,tok.batch_decode(output,skip_special_tokens=True)):
            abstain=norm(ans) in ("unknown","i don't know","i dont know","")
            supported=bool(norm(ans)) and (" "+norm(ans)+" ") in (" "+norm(context)+" ") if idx is not None and not abstain else None
            rows.append(dict(mode=mode,id=qid,answer=ans,reference_answers=refs,source_id=idx,gold_id=gold,exact=max(float(norm(ans)==norm(r)) for r in refs),f1=max(f1(ans,r) for r in refs),abstain=abstain,lexical_support=supported,generation_batch_ms=elapsed))
metrics={}
for mode in dict.fromkeys(r["mode"] for r in rows):
    group=[r for r in rows if r["mode"]==mode]; support=[r["lexical_support"] for r in group if r["lexical_support"] is not None]
    metrics[mode]={k:float(np.mean([r[k] for r in group])) for k in ["exact","f1","abstain","generation_batch_ms"]}
    metrics[mode]["lexical_support"]=float(np.mean(support)) if support else None
    metrics[mode]["support_denominator"]=len(support)
    metrics[mode]["source_recall@1"]=float(np.mean([r["source_id"]==r["gold_id"] for r in group])) if mode!="Closed book" else None
Path("artifacts").mkdir(exist_ok=True)
Path("artifacts/answer_metrics.json").write_text(json.dumps(metrics,indent=2))
Path("artifacts/answer_predictions.json").write_text(json.dumps(rows,indent=2))
print(json.dumps(metrics,indent=2))
