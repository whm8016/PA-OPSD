"""Exploratory follow-up. Same folds; isolate the general-learner baseline."""
import time
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from .common import data,lines,dump,checked,BASE
from .predict_history import columns,model

NAMES=("A","global","last20","window","recent","counts","residual","pooled")
EXTRAS={"A":[],"global":["g"],"last20":["20"],"window":["w"],"recent":["s","w"],
        "counts":["w","c"],"residual":["w","r"],"pooled":["w","p"]}
def more(rows,clusters,X,ix):
    # Cluster exclusion is by entire item, so latest evidence is still latest among retained items.
    counts=X[:,:,ix["counts"]]
    prior=X[:,:,ix["recent"].start]
    hit,miss=counts[:,:,0::2],counts[:,:,1::2]
    residual=(hit-(hit+miss)*prior[:,:,None])/(hit+miss+5)
    pair=np.zeros((*prior.shape,2))
    for i,r in enumerate(rows):
        old=r["detail"]
        assert len({x["q"] for x in old})==len(old)
        for k in range(6):
            seen=old if k==0 or k-1==r["fold"] else [x for x in old if clusters[x["q"]]["fold"]!=k-1]
            n=len(seen)
            hits=sum(v["ok"] for v in seen)
            pair[i,k,0]=(hits-n*prior[i,k])/(n+5)
            pair[i,k,1]=int(n>=2)
            assert n<=counts[i,k].sum() and bool(n)==bool(counts[i,k].sum())
    return np.concatenate([X,residual,pair],axis=2)

def run(out,folder,fit,inventory,mode,smoke=None):
    assert mode in ("smoke","full")
    full=mode=="full"
    config=data.read_json(checked(folder,"counts.json"))
    primary=data.read_json(checked(fit,"verified.json"))
    assert primary["folder"]==folder and primary["mode"]=="full"
    assert data.digest(out/"code"/"predict_history.py")==primary["code"]
    settings=dict(source=folder,fit=fit,plan=data.digest(BASE/"补充对照.md"),arms=EXTRAS,code=data.digest(out/"code"/"more_history.py"))
    dump(out/"settings.json",settings)
    if full:
        assert settings==data.read_json(checked(smoke,"settings.json"))
        assert len(data.read_jsonl(checked(smoke,"gradients.jsonl")))==1
    clusters=data.read_json(checked(folder,"clusters.json"))
    meta=data.read_jsonl(checked(folder,"samples.jsonl"))
    raw=data.read_jsonl(checked(folder,"outcomes.jsonl"))
    items={r["q"]:r for r in data.read_jsonl(checked(inventory,"items.jsonl"))}
    groups=data.read_jsonl(checked(fit,"samples.jsonl"))
    reference={x["index"]:x["p"] for x in data.read_jsonl(checked(fit,"predictions.jsonl"))}
    X=np.load(checked(folder,"features.npy"),allow_pickle=False)
    ix=columns(config["dims"])
    datax=more(meta,clusters,X,ix)
    y=np.array([z["y"] for z in raw])
    text=np.asarray([items[r["q"]]["body"] for r in meta],object)
    outrows={}
    stats=[]
    start=time.monotonic()
    for j,cell in enumerate(groups if full else groups[:1]):
        tr=np.array(cell["train"])
        te=np.array(cell["test"])
        k=cell["feature_variant"]
        tok=TfidfVectorizer(analyzer="char",ngram_range=(1,3),min_df=2,sublinear_tf=True)
        train=tok.fit_transform(text[tr])
        test=tok.transform(text[te])
        scale=StandardScaler().fit(datax[tr,k])
        def design(words,A,keys):
            features=scale.transform(A)
            win=features[:,ix["recent"]]*.3
            blocks={"g":win[:,:2],"20":win[:,4:6],"w":win,"s":features[:,ix["structure"]]*.1,
                    "c":features[:,ix["counts"]]*.1,"r":features[:,-5:-2]*.1,"p":features[:,-2:]*.1}
            return hstack([words,features[:,ix["hist"]]*.3]+[blocks[n] for n in keys],format="csr")
        scores={}
        grad={}
        for name,keys in EXTRAS.items():
            z=design(train,datax[tr,k],keys)
            w=design(test,datax[te,0],keys)
            _,v,g=model(z,y[tr],w)
            scores[name]=v
            grad[name]=g
            if name in ("A","recent"):
                assert np.allclose(v,[reference[i][name] for i in te],atol=1e-7,rtol=1e-7)
        for b,i in enumerate(te):
            assert int(i) not in outrows
            outrows[int(i)]=dict(index=int(i),key=cell["key"],q=meta[i]["q"],student=meta[i]["student"],
                                   n=len(meta[i]["detail"]),p={k:float(v[b]) for k,v in scores.items()})
        stats.append(dict(key=cell["key"],arms=grad))
        if (j+1)%25==0:print(j+1,len(outrows),round(time.monotonic()-start,1))
    if full:assert sorted(reference)==sorted(outrows)
    lines(out/"gradients.jsonl",stats)
    lines(out/"samples.jsonl",groups if full else groups[:1])
    lines(out/"predictions.jsonl",[outrows[k] for k in sorted(outrows)])
    print(len(outrows),"A and recent replayed")
