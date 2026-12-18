"""Freeze two training-only designs and predictions before loading evaluation labels."""
from pathlib import Path
import joblib
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from .model import fit,predict,encode,unpack_public
from ..harness.experiment import data, dump, lines, packet, start, summary, src


def raw_rows():
    return [data.read_jsonl(src/k) for k in ("sft_memory_first.jsonl","stage2.jsonl",data.DEV_PROMPTS)]


def run(out):
    assert __debug__
    train,stage,dev=raw_rows()
    assert list(map(len,(train,stage,dev)))==[420,140,140]
    ids=[r["sample_id"] for r in train+stage+dev]
    assert len(set(ids))==700
    labels=np.array([data.assistant_target(t)["diagnosis"] for t in train])
    groups=np.full(420,-1,int)
    for j,part in enumerate(packet.tb.components([dict(data.group_metadata(r),index=i) for i,r in enumerate(train)])):
        for r in part:
            groups[r["index"]]=j
    assert min(groups)>=0 and not any(data.overlaps(train,stage+dev).values())
    files=[Path(__file__),Path(__file__).with_name("model.py"),out.parent/"预案.md",src/"sft_memory_first.jsonl",
           src/"stage2.jsonl",src/data.DEV_PROMPTS]
    dump(out/"config.json",dict(files={str(f):data.digest(f) for f in files},ids=ids,groups=groups.tolist(),judge=0))
    cases=[]
    meta=[]
    for i,t in enumerate(train+stage+dev):
        cur,h=unpack_public(t)
        x=encode(cur,h)
        assert len(h)==199
        from ..harness.features import fields
        cases.append(x)
        meta.append(dict(id=ids[i],qid=fields(cur)["qid"],removed=199-int(x["hist"][0])))
    lines(out/"features.jsonl",[dict(**m,**v) for v,m in zip(cases,meta,strict=True)])
    report=[]
    for seed in [42,314,2718]:
        cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed)
        preds={}
        for j,(a,b) in enumerate(cv.split(groups,labels,groups)):
            assert not any(data.overlaps([train[i] for i in a],[train[i] for i in b]).values())
            model,d=fit([cases[i] for i in a],labels[a])
            z=predict([cases[i] for i in b],model)
            for k,v in z.items():
                preds.setdefault(k,np.empty(420,object))[b]=v
            dump(out/f"{seed}_fold{j}.json",dict(train=a.tolist(),held=b.tolist(),audit=d))
        metrics={k:summary(labels.tolist(),v.tolist()) for k,v in preds.items()}
        lines(out/f"{seed}_oof.jsonl",[dict(**meta[i],gold=labels[i],**{k:v[i] for k,v in preds.items()}) for i in range(420)])
        report.append(metrics)
        print(seed,[(k,m["correct"],m["macro_f1"]) for k,m in metrics.items()],flush=True)
    choose="depth_model" if all(sum(t["depth_model"][k]-t["base"][k] for t in report)>=0 for k in ("correct","macro_f1")) else "base"
    print("selected",choose,flush=True)
    model,audit=fit(cases[:420],labels)
    joblib.dump(model,out/"model.joblib")
    dump(out/"selection.json",dict(selected=choose,report=report,audit=audit))
    predictions=predict(cases[420:],model)
    lines(out/"blind.jsonl",[dict(**meta[i+420],**{k:v[i] for k,v in predictions.items()},selected=predictions[choose][i]) for i in range(280)])
    dump(out/"freeze.json",{f.name:data.digest(f) for f in out.iterdir() if f.is_file()})


if __name__=="__main__":
    start(run)
