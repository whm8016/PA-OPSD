"""Pair full-denominator official Content and independent complete-pair summaries."""
from .freeze_eval import plan,read,load,sha,BASE as root,ARMS as arms
import json,sys
from pathlib import Path
from scripts.experiments.study_cards.harness.cross_scores import stat as legacy,KEYS,bounds
import numpy as np
def stat(rows,coef):
    s=legacy(rows,coef)
    if not s:return None
    points=np.stack([bounds(x,coef) for x in rows]).reshape(len(rows),-1)
    assert np.allclose(points.mean(0),np.asarray(s['bounds']).ravel())
    for mode,ids in [('ci',[x['qid'] for x in rows]),('by_student',[x['id'] for x in rows])]:
        keys,inv=np.unique(ids,return_inverse=True)
        cluster=np.zeros((len(keys),points.shape[1]))
        np.add.at(cluster,inv,points)
        w=np.random.default_rng(1216).multinomial(len(keys),[1/len(keys)]*len(keys),size=20000)
        samples=((w@cluster)/(w@np.bincount(inv))[:,None]).reshape(-1,2,len(KEYS))
        s[mode]=[np.quantile(samples[:,i],q,axis=0).tolist() for i,q in enumerate([.025,.975])]
    return s
from collections import Counter
assert __debug__
m=load(root/'model_queue01/manifest.json')
jobs,links,pr=plan(m['stage'],m['audit'])
assert m['builder']==sha(Path(__file__).with_name('freeze_eval.py'))
assert (jobs,links)==(read(root/'model_queue01/jobs.jsonl'),read(root/'model_queue01/links.jsonl'))
assert load(root/'model_checked.json')['queue']==sha(root/'model_queue01/manifest.json')
assert load(root/'model_checked.json')['script']==sha(Path(__file__).with_name('grade.py'))
q=root/"model_evaluation"
assert load(q/"config.json")==dict(load(root/"model_checked.json"),authorization=sha(root/"content_authorization.json"))
raw=read(q/"calls.jsonl")
scores=read(q/"scores.jsonl") if (q/"scores.jsonl").exists() else []
invalid=read(q/"failures.jsonl") if (q/"failures.jsonl").exists() else []
assert len(raw)==len(jobs)==m['jobs']<=273
attempts=[load(f) for f in (q/"attempts").glob("*.json")]
for logs in (raw,scores+invalid,attempts):
    assert sorted(x["slot"] for x in logs)==list(range(1,len(jobs)+1))
    for x in logs:
        assert all(x[k]==jobs[x["slot"]-1][k] for k in ("arm","id"))
        assert x.get("model",pr["judge"])==pr["judge"]
success={x["slot"] for x in raw if x.get("status")==200}
assert all(x["slot"] in success for x in scores)
cache={(x["id"],x["arm"]):x["content_scores"] for x in scores}
data=[]
for r,l in zip(read(root/"full_panel01/dev.jsonl"),links,strict=True):
    assert r["id"]==l["id"] and r["j"]+1==l["i"]
    src=l["source"]
    point=dict(i=l["i"],id=r["id"],qid=r["q"],source=src,scores=l["prior"].copy())
    for arm in arms:
        name=src[arm]
        point["scores"][arm]=cache.get((r["id"],name)) if name in arms else point["scores"][name]
    data.append(point)
assert len(data)==140 and len({r["qid"] for r in data})==92
report=dict(keys=KEYS,protocol={k:v for k,v in pr.items() if k!="ids"},arms={},pairs={},entry=sha(Path(__file__)),
         usage={k:sum((x.get("usage") or {}).get(k,0) for x in raw) for k in ("prompt_tokens","completion_tokens","total_tokens")},
         no_usage=sum(not x.get("usage") for x in raw),attempts=len(attempts),valid_new=len(scores),invalid_new=len(invalid),
         reused=280-len(attempts),models=Counter(x.get("model") for x in raw),sources={a:Counter(v["source"][a] for v in data) for a in arms})
for a in ["uniform",*arms]:
    report["arms"][a]=dict(**stat(data,{a:1}),valid=sum(t["scores"][a] is not None for t in data))
for a,b in [("paired","plain"),("plain","uniform"),("paired","uniform")]:
    co={a:1,b:-1}
    both=[x for x in data if all(x["scores"][k] for k in co)]
    report["pairs"][a+"-"+b]=dict(full=stat(data,co),complete=stat(both,co))
dest=root/sys.argv[1]
dest.mkdir()
(dest/"paired.jsonl").write_text("".join(json.dumps(t,ensure_ascii=False)+"\n" for t in data),"utf8")
(dest/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),"utf8")
print(report["usage"],"valid",len(scores),"invalid",len(invalid))
for name,d in list(report["arms"].items())+[(n,v["full"]) for n,v in report["pairs"].items()]:
    print(name,[x[4] for x in d["bounds"]],[x[4] for x in d["ci"]])
