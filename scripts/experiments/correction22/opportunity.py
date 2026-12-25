"""Deployment-side opportunity analysis. Replays the existing retrieval rules, never modifies any prompt."""
from collections import Counter
from pathlib import Path
import random,sys
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from . import R,O,P,sha,read,rows,lines,dump,hidden,card,qid,header
from .panel import get_plan
from .inputs import PINS,OFFICIAL
from .wording import ARMS_DEV, changes
from ..education21 import records as rec
from ..grounded42 import retrieve as prev

PROTOCOL=R/"卡片选题约定.md"
BASE=O/"grounded42_20261220_r1/long01"
PIN="d343c1648371b6ed96b1825239f67dd93d6c18101419961f43bc017edc697fb8"
def version():
    setup=read(BASE/"setup.json")
    assert PIN==sha(BASE/"setup.json") and sha(BASE/"choices.jsonl")==setup["hashes"]["choices.jsonl"]
    assert sha(Path(prev.__file__))==setup["program"] and setup["sklearn"]==sklearn.__version__
    assert setup["methods"]==list(prev.METHODS)
    assert sha(Path(rec.__file__))=="56d240b13019646fc0bfb172f2b7cbd669c62fde0a9ec704ff322ed6d6683fe2"
    assert sha(rec.TABLE)==rec.EXPECTED[rec.TABLE] and sha(OFFICIAL)==PINS[OFFICIAL]
    return dict(training=PIN,sklearn=sklearn.__version__,algorithm=setup["program"],protocol=sha(PROTOCOL),
                dev=sha(P/"dev.jsonl"),input=sha(OFFICIAL),program=sha(Path(__file__)))

def key(c,o):
    return c["q"]+"|"+o["q"]

def entry(x):
    return x["q"],x["t"],x["y"]

def identified(x):
    f=rec.fields(x)
    return f["qid"],f["date"].isoformat(timespec="microseconds"),int(f["result"]=="正确")

def one(i,c,history,visible):
    assert all(x["t"]<c["t"] for x in history)
    pruned=[o for o in history if o["q"]!=c["q"] and o["cluster"]!=c["cluster"]]
    assert pruned
    vec=[prev.features(r) for r in [c,*pruned]]
    tf=TfidfVectorizer(analyzer="char",ngram_range=(2,4),smooth_idf=True,norm="l2",sublinear_tf=False)
    m=tf.fit_transform([f["raw"] for f in vec])
    sim=(m[1:]@m[0].T).toarray().ravel()
    loc={identified(v):n for n,v in enumerate(visible,1)}
    assert len(loc)==len(visible) and set(loc)<={entry(x) for x in history}
    def prepare(o):
        return dict(i=i,q=c["q"],old=o["q"],visible=loc.get(entry(o)),j=o["j"],time=o["t"],ok=bool(o["y"]))
    candidates=[dict(**prepare(o),**prev.score(vec[0],f,float(s))) for o,f,s in zip(pruned,vec[1:],sim,strict=True)]
    selected={k:prev.choose(candidates,k) for k in prev.METHODS}
    listed={};lookup={}
    top={v["j"] for v in selected.values() if v}
    for o in history:
        pos=loc.get(entry(o))
        if pos is not None:
            z=dict(**prepare(o),eligible=c["q"]!=o["q"] and c["cluster"]!=o["cluster"])
            if pos in listed:
                assert {k:v for k,v in listed[pos].items() if k!="j"}=={k:v for k,v in z.items() if k!="j"}
            else:listed[pos]=z
        if pos or o["j"] in top:
            bodies=[prev.normalize(t["body"]) for t in (c,o)]
            assert lookup.setdefault(key(c,o),bodies)==bodies
    assert sorted(listed)==list(range(1,len(loc)+1))
    row=dict(i=i,q=c["q"],current=c["t"],raw=len(history),eligible=len(candidates),card=len(loc),
             card_after=sum(bool(h["visible"]) for h in candidates),picks=selected)
    return row,[listed[k] for k in sorted(listed)],lookup

def reproduce():
    train=rec.inputs();old=rows(BASE/"choices.jsonl")
    assert len(old)==len(train)==128
    for i,(x,t,r) in enumerate(zip(rows(P/"fit.jsonl"),train,old,strict=True),1):
        assert t["sample_id"]==x["id"] and t["cur"]["q"]==qid(x)
        row,_,_=one(i,t["cur"],t["h"],card(x)["可引用历史"])
        assert row==r, i

def prepare(folder):
    folder.mkdir()
    meta=version();plan=get_plan()
    reproduce()
    print("replayed all 128, eight methods",flush=True)
    raw=[(v["_key"],v["question_info"],v["history_info"]) for v in rows(OFFICIAL)]
    dev=rows(P/"dev.jsonl")
    assert len(raw)==len(dev)==140 and [t["id"] for t in dev]==plan["dev"] and not plan["sealed"]
    tab={x["question_id"]:x for x in rows(rec.TABLE)}
    results=[];bodies={}
    for i,(x,(uid,now,history)) in enumerate(zip(dev,raw,strict=True),1):
        assert uid==x["id"] and "当前题\n"+now==header(x) and len(history)==199
        c=rec.event(i-1,200,now,tab)
        hh=[rec.event(i-1,j,h,tab) for j,h in enumerate(history,1)]
        assert c["q"]==qid(x) and all(y["t"]<=c["t"] for y in hh)
        older=[o for o in hh if o["t"]<c["t"]]
        row,vis,lookup=one(i,c,older,card(x)["可引用历史"])
        for k,v in lookup.items():assert bodies.setdefault(k,v)==v
        results.append(dict(**row,image="image_" in header(x),entries=vis))
    assert sum(t["card"] for t in results)==362 and sum(t["raw"] for t in results)==27860-201
    assert len(set(t["q"] for t in results))==92 and sum(t["image"] for t in results)==54
    keys=sorted(bodies);random.Random(4222140).shuffle(keys)
    lines(folder/"choices.jsonl",results)
    dump(folder/"keys.json",keys)
    lines(folder/"masked.jsonl",[dict(n=i,now=bodies[k][0],old=bodies[k][1]) for i,k in enumerate(keys,1)])
    dump(folder/"setup.json",dict(**meta,old_n=128,n=140,terms=len(keys),seed=4222140,api=0,steps=0,
                                  files={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    (folder/"notes").mkdir()
    print("items",len(keys),"card",sum(t["card"] for t in results),"eligible",sum(t["eligible"] for t in results))

def check(folder):
    t=read(folder/"setup.json")
    assert all(t[k]==x for k,x in version().items())
    assert all(sha(folder/p)==h for p,h in t["files"].items())
    return t

def marked(folder):
    return sorted((x for p in (folder/"notes").glob("*.jsonl") for x in rows(p)),key=lambda x:x["n"])

def parse(text,start):
    notes=[]
    for k,l in enumerate(text.strip().splitlines(),start):
        c,r=l.strip().split(maxsplit=1)
        assert c in ("0","1","2","?") and len(r)>=4 and k>0
        notes.append(dict(n=k,label=c,reason=r))
    assert notes
    return notes

def annotate(folder,start,text):
    meta=check(folder)
    assert not (folder/"lock.json").exists()
    notes=parse(text,start);prevs=marked(folder)
    assert [z["n"] for z in prevs]==list(range(1,start))
    last=notes[-1]["n"];assert last<=meta["terms"]
    lines(folder/"notes"/("%03d_%03d.jsonl"%(start,last)),notes)
    print("recorded",start,last,meta["terms"])

def lock(folder):
    meta=check(folder)
    allnotes=marked(folder)
    assert [z["n"] for z in allnotes]==list(range(1,meta["terms"]+1))
    for x in allnotes:assert [x]==parse(x["label"]+" "+x["reason"],x["n"])
    dump(folder/"lock.json",dict(setup=sha(folder/"setup.json"),reviewer="Codex AI",posthoc=True,api=0,
        labels={p.name:sha(p) for p in (folder/"notes").glob("*.jsonl")}))
    print("locked",len(allnotes))

def lookup(t,idx):
    if t is None:return None
    return dict(**t,**idx[t["q"]+"|"+t["old"]])

def evidence(visible):
    eligible=[x for x in visible if x["eligible"]]
    direct=[x for x in visible if x["label"]=="2"]
    return dict(card=bool(visible),any_direct=bool(direct),any_eligible=any(x["label"]=="2" for x in eligible),
                right=any(x["ok"] for x in direct),wrong=any(not x["ok"] for x in direct),
                only_wrong=bool(direct) and not any(x["ok"] for x in direct),
                partial=any(x["label"]=="1" for x in visible),unknown=any(x["label"]=="?" for x in visible))

def describe(ls):
    a=Counter("none" if v is None else v["label"] for v in ls)
    assert sum(a.values())==len(ls)
    return dict(n=len(ls),labels={t:a[t] for t in ("2","1","0","?","none")},
                wrong=sum(int(x is not None and not x["ok"]) for x in ls),
                direct_wrong=sum(int(x is not None and not x["ok"] and x["label"]=="2") for x in ls),
                off_card=sum(int(x is not None and not x["visible"]) for x in ls))

def selection(group):
    qs=[t["q"] for t in group]
    values={a:[t["picks"][a] for t in group] for a in prev.METHODS}
    direct={k:[x is not None and x["label"]=="2" for x in v] for k,v in values.items()}
    direct.update({k:[x["availability"][k] for x in group] for k in ("any_eligible","right")})
    pairs=list(prev.COMPARISONS)+[("any_eligible","math_card"),("right","right_card")]
    return dict(n=len(group),q=len(set(qs)),cards={k:sum(x["availability"][k] for x in group) for k in evidence([])},
                methods={a:describe(v) for a,v in values.items()},
                changes={a+"-"+b:changes(direct[a],direct[b],qs) for a,b in pairs})

def attach(ls):
    return dict(n=len(ls),q=len({t["q"] for t in ls}),
       arms={a:{k:sum(int(x["answers"][a][k]) for x in ls) for k in
         ("transfer_end","transfer_step","progress","error","process","unsupported","guided_end")} for a in ARMS_DEV})

def evaluate(dest,folder,local):
    dest.mkdir()
    cfg=check(folder)
    seal=read(folder/"lock.json")
    assert seal["setup"]==sha(folder/"setup.json")
    assert seal["labels"]=={p.name:sha(p) for p in (folder/"notes").glob("*.jsonl")}
    keys=read(folder/"keys.json")
    idx=dict(zip(keys,marked(folder),strict=True))
    assert len(idx)==cfg["terms"]
    out=[];tot=0
    for row in rows(folder/"choices.jsonl"):
        visible=[lookup(x,idx) for x in row["entries"]]
        choices={a:lookup(x,idx) for a,x in row["picks"].items()}
        acc=evidence(visible)
        assert not (acc["right"] and acc["only_wrong"])
        assert all((t is None or (t["time"]<row["current"] and t["old"]!=row["q"])) for t in choices.values())
        out.append(dict(row,entries=visible,picks=choices,availability=acc))
        tot+=len(visible)
    assert tot==362 and len(out)==140
    summary={key:selection(ls) for key,ls in [("all",out),("text",[x for x in out if not x["image"]]),
                                            ("image",[x for x in out if x["image"]])]}
    word=read(local/"verified.json")
    assert sha(local/"dev.jsonl")==word["hashes"]["dev.jsonl"]
    assert all(sha(R/k/"verified.json")==h for k,h in word["inputs"].items())
    for x,v in zip(out,rows(local/"dev.jsonl"),strict=True):
        assert (x["i"],x["q"],x["image"],x["card"])==(v["i"]+1,v["q"],v["image"],v["visible"])
        x["answers"]=v["answers"]
    groups=dict(all=out,direct=[x for x in out if x["availability"]["any_direct"]],
         no_direct=[x for x in out if not x["availability"]["any_direct"]],
         only_wrong=[x for x in out if x["availability"]["only_wrong"]],
         right=[x for x in out if x["availability"]["right"]],silent=[x for x in out if x["card"]==0])
    assert len(groups["direct"])==len(groups["only_wrong"])+len(groups["right"])
    behavior={k:attach(v) for k,v in groups.items()}
    for a in ARMS_DEV:
        for k,t in behavior["all"]["arms"][a].items():assert t==word["dev"]["all"]["arms"][a][k]
    lines(dest/"inspected.jsonl",out)
    result=dict(locked=sha(folder/"lock.json"),data=sha(dest/"inspected.jsonl"),source=folder.name,
                local=sha(local/"verified.json"),counts=summary,behavior=behavior,api=0,steps=0,dev=140,
                eligible=sum(x["eligible"] for x in out),card_after=sum(x["card_after"] for x in out),
                unique=cfg["terms"],no_generation=True)
    dump(dest/"verified.json",result)
    print("cards",summary["all"]["cards"],"methods",{k:v["labels"]["2"] for k,v in summary["all"]["methods"].items()})

if __name__=="__main__":
    mode,name,*args=sys.argv[1:]
    assert name.isalnum()
    home=R/name
    if mode=="mark":annotate(home,int(args[0]),sys.stdin.read())
    elif mode=="lock":lock(home)
    elif mode=="prepare":
        hidden()
        prepare(home)
    elif mode=="summary":
        hidden()
        assert len(args)==2 and all(v.isalnum() for v in args)
        evaluate(home,R/args[0],R/args[1])
    else:raise ValueError(mode)
