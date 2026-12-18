"""Secondary analysis. Reuse the primary denominators and paired inference code."""
from .common import data,lines,dump,checked
from .more_history import NAMES
from . import score_history as scoring

def run(out,fit,primary):
    rows=data.read_jsonl(checked(primary,"paired.jsonl"))
    pred=data.read_jsonl(checked(fit,"predictions.jsonl"))
    z=[]
    for a,b in zip(rows,pred,strict=True):
        assert all(a[k]==b[k] for k in ("student","q","index","key"))
        assert all(abs(a["p"][k]-b["p"][k])<1e-6 for k in ("A","recent"))
        z.append(dict(a,**b))
    lines(out/"paired.jsonl",z)
    config=data.read_json(checked(fit,"settings.json"))
    pairs=[("global","A"),("last20","A"),("window","A"),("window","global"),("window","last20"),
           ("recent","window"),("counts","window"),("residual","window"),("pooled","window")]
    # This stage runs in its own isolated process. Use the identical weighting and resampling implementation.
    scoring.ARMS=NAMES
    scoring.PAIRS=pairs
    stats={}
    for k,group in {"all":z,"new":[r for r in z if r["split"]=="audit"],"active":[r for r in z if r["supported"]],
                    "same_day":[r for r in z if r["same_day"]],"multiple":[r for r in z if r["n"]>=2],
                    "one":[r for r in z if r["n"]==1],"cross_day":[r for r in z if r["supported"] and not r["same_day"]],
                    "at_least_7d":[r for r in z if r["supported"] and r["nearest"]>=7]}.items():
        stats[k]=scoring.analyze(group,5000 if k in ("all","new") else 2000)
        print(k,len(group),{arm:round(x["logloss"],6) for arm,x in stats[k]["metrics"].items()})
    dump(out/"summary.json",stats)
    dump(out/"settings.json",dict(fit=config,primary=primary,contrasts=pairs,arms=NAMES))
