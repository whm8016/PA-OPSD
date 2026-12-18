"""Verify deployment readout on stripped prompts, then join held-out diagnosis labels."""
from pathlib import Path
import sys
import joblib
import numpy as np
from sklearn.metrics import confusion_matrix,f1_score
from .train import raw_rows, data,src, dump,lines,start
from .model import predict,encode,unpack_public,prior
from ..harness.experiment import root
from ..harness.audit import macro
from ..harness.paired_fit import readout
from scipy.sparse import hstack


def run(out):
    d=Path(sys.argv[2])
    assert __debug__ and (d/"status").read_text()=="complete"
    for k,v in data.read_json(d/"freeze.json").items():
        assert data.digest(d/k)==v
    for k,v in data.read_json(d/"config.json")["files"].items():
        assert data.digest(Path(k))==v
    model=joblib.load(d/"model.joblib")
    choice=data.read_json(d/"selection.json")["selected"]
    rel=root/"harness_release_20261216_r2/public.jsonl"
    old=data.read_jsonl(rel)
    raw,stage,dev=raw_rows()
    test=stage+dev
    assert len(old)==len(test)==280
    blind=data.read_jsonl(d/"blind.jsonl")
    features=[]
    for x,b,c in zip(test,blind,old,strict=True):
        assert b["id"]==x["sample_id"]==c["id"]
        cur,h=unpack_public(x)
        _,past=prior(cur,h)
        f=encode(cur,[s for s,_ in past])
        assert f==encode(cur,h) and len(h)-len(past)==b["removed"]
        features.append(f)
    assert features==[{k:t[k] for k in f} for t in data.read_jsonl(d/"features.jsonl")[420:]]
    new=predict(features,model)
    oldfile=root/"harness_paired_20261216_r1/model420.joblib"
    assert data.digest(oldfile)==data.read_json(root/"harness_verify_20261216_r1/config.json")["artifacts"][oldfile.name]
    clf=joblib.load(oldfile)
    tok,scale=clf["transform"]
    core=np.array([t["core"] for t in features])
    basic=hstack([tok.transform([t["text"] for t in features]),scale[0].transform([t["hist"] for t in features]),.3*scale[1].transform(core)],format="csr")
    pred=readout(clf["tree"],core,clf["models"]["base0"].predict(basic))
    for i,(x,b,c) in enumerate(zip(test,blind,old,strict=True)):
        assert pred[i]==c["strict_candidate"],(i,pred[i],c["strict_candidate"])
        assert all(new[k][i]==b[k] for k in new) and b["selected"]==b[choice]
    # Only after all decisions have been locked and independently reproduced.
    refs=data.read_jsonl(src/data.DEV_REFERENCES)
    assert [r["sample_id"] for r in refs]==[t["sample_id"] for t in dev]
    truth=[data.assistant_target(t)["diagnosis"] for t in stage]+[t["target"]["diagnosis"] for t in refs]
    rows=[dict(**t,old=v["prediction"],cut=v["strict_candidate"],gold=g) for t,v,g in zip(blind,old,truth,strict=True)]
    lines(out/"paired.jsonl",rows)
    report={}
    for name,part in [("stage",rows[:140]),("dev",rows[140:])]:
        by=report[name]={}
        for k in ("old","cut","base","depth_model"):
            guess=[t[k] for t in part]
            metrics=macro(part,guess)
            v=macro([dict(t,old=t["cut"]) for t in part],guess)
            gold=[t["gold"] for t in part]
            assert abs(metrics["macro_f1"]-f1_score(gold,guess,average="macro"))<1e-10
            order=list(metrics["classes"])
            conf=confusion_matrix(gold,guess,labels=order)
            assert conf.sum()==140
            by[k]=dict(**metrics,vs_cut=v["ci_macro_delta"],diff_cut=v["paired"],matrix_labels=order,matrix=conf.tolist(),
                       empty=sum(not g for g in guess),ties=sum(bool(t["removed"]) for t in part))
            print(name,k,metrics["correct"],metrics["macro_f1"],v["ci_macro_delta"],metrics["ci_macro_delta"])
    dump(out/"summary.json",report)
    dump(out/"proof.json",dict(selected=choice,features=280,strict_reproduced=280,
        frozen=data.digest(d/"freeze.json"),code=data.digest(Path(__file__)),base=data.digest(rel),api=0))


if __name__=="__main__":
    start(run)
