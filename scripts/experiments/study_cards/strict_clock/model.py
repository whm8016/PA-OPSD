"""Public-only, strictly earlier history. Keeps the original four-way classifier interface."""
import math

import numpy as np
from scipy.sparse import hstack
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..harness.paired_fit import router, readout
from ..harness.learn import variables
from ..harness.features import fields, packet


def prior(current, history):
    item = fields(current)
    if item["date"] is None:
        raise ValueError("undated current")
    keep = []
    for raw in history:
        h = fields(raw)
        if h["date"] is None or h["date"] > item["date"]:
            raise ValueError("undated or future")
        if h["date"] < item["date"]:
            keep.append((raw,h))
    return item,keep


def levels(item, past):
    tags=item["concepts"]
    valid=[h for _,h in past if h["result"] in ("正确","错误")]
    # Tags are supplied coarse-to-fine. These are observed prefixes, not an external ontology.
    broad=[h for h in valid if set(tags)&set(h["concepts"])]
    ref=(1+sum(h["result"]=="正确" for h in broad))/(2+len(broad))
    result=[]
    for j in (1,2,3,-1):
        needed=tags if j==-1 else tags[:j]
        matched=[h for h in broad if needed and h["concepts"][:len(needed)]==needed]
        ok=[h for h in matched if h["result"]=="正确"]
        def gap(rows):
            if not rows:
                return -1.0
            return math.log1p((item["date"]-max(x["date"] for x in rows)).total_seconds()/86400)
        result.extend([math.log1p(len(ok)), math.log1p(len(matched)-len(ok)),
                       float(not matched),float(not ok),gap(matched),gap(ok),
                       (1+len(ok))/(2+len(matched))-ref])
    return result


def encode(current, history):
    item, past = prior(current, history)
    h=[s for s,_ in past]
    stats=list(packet.tb.offline.history_statistics(h,current).values())
    core,_,_=variables({"hist":stats,"pool":[]},current,h)
    stem=packet.tb.question_history.stem({"messages":[{},{"content":"\n\n### CURRENT QUESTION\n"+current}]})
    return dict(text=stem,hist=[-1 if t is None else t for t in stats],core=list(map(float,core)),
                depth=levels(item,past))


def unpack_public(row):
    prompt={"messages":row["messages"][:2]}
    cur,h=packet.tb.cc.unpack(prompt)
    return cur,h


def matrix(rows,model):
    w=model["tokenizer"].transform([r["text"] for r in rows])
    vectors=[model[k].transform([r[k] for r in rows])*scale
             for k,scale in [("hist",1),("core",.3),("depth",.15)]]
    return {"base":hstack([w,*vectors[:2]],format="csr"),
            "depth_model":hstack([w,*vectors],format="csr")}


def predict(rows,model):
    mats=matrix(rows,model)
    return {k:readout(model["tree"],np.array([r["core"] for r in rows]),model["classifiers"][k].predict(x))
            for k,x in mats.items()}


def fit(rows, labels):
    y=np.asarray(labels)
    model={"tokenizer":TfidfVectorizer(analyzer="char",ngram_range=(1,3),min_df=2,sublinear_tf=True).fit([r["text"] for r in rows]),
           "classifiers":{}}
    for k in ("hist","core","depth"):
        model[k]=StandardScaler().fit([r[k] for r in rows])
    core=np.array([r["core"] for r in rows])
    model["tree"]=router.fit_tree(core[:,[0,1,6,3,4,5]],y,2,16)
    classes,i,n=np.unique(y,return_counts=True,return_inverse=True)
    assert len(classes)==4
    weights=len(rows)/(4*n[i])
    onehot=np.eye(4)[i]
    diagnostics={}
    for k,x in matrix(rows,model).items():
        clf=LogisticRegression(C=1.0,max_iter=1200,tol=1e-9).fit(x,y,sample_weight=weights)
        assert np.array_equal(classes,clf.classes_)
        # Summed multinomial NLL plus ||W||^2/2. No regularization on intercept.
        d=(softmax(clf.decision_function(x),axis=1)-onehot)*weights[:,None]
        grad=(x.T@d).T+clf.coef_
        at_zero=(x.T@((.25-onehot)*weights[:,None])).T
        a=float(np.linalg.norm(at_zero))
        b=float(np.linalg.norm(clf.coef_))
        res=float(max(abs(grad).max(),abs(d.sum(0)).max())/len(y))
        assert a>0 and b>0 and res<1e-4 and 0<clf.n_iter_[0]<1200
        diagnostics[k]=dict(gradient_at_zero=a,weight_change=b,residual_per_row=res,iterations=int(clf.n_iter_[0]))
        model["classifiers"][k]=clf
    return model,diagnostics
