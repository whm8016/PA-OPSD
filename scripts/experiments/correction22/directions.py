"""Compare logit derivatives on previously cached, identical 420 SFT prefixes. CPU only."""
from pathlib import Path
from collections import Counter
import math, statistics, sys, re
import torch
from safetensors import safe_open
from . import R, BASE, read, rows, sha, lines, dump, hidden
from .counterfactual import compute
from .data import verify_probe
from .panel import get_plan

PROTOCOL=R/"换方向约定.md"
METHODS=("forward","reverse","js")
CONDITIONS=("teacher","generic","feedback")
EPS=1e-10


def sign(x):
    return None if x is None else int(x>EPS)-int(x< -EPS)


def vector(z,t):
    """Divergences, derived gradients on all student logits, and max errors vs autograd."""
    assert z.ndim==1 and z.shape==t.shape and not t.requires_grad and t.device.type==z.device.type=="cpu"
    assert z.isfinite().all() and t.isfinite().all()
    y=z.detach().double().requires_grad_(True)
    lp=y.log_softmax(0)
    lq=t.detach().double().log_softmax(0)
    lm=torch.logaddexp(lp,lq)-math.log(2)
    p,q=lp.exp(),lq.exp()
    values=dict(forward=(q*(lq-lp)).sum(),reverse=(p*(lp-lq)).sum(),
                js=((p*(lp-lm)).sum()+(q*(lq-lm)).sum())/2)
    assert all(v.isfinite() and v>=-1e-12 for v in values.values())
    assert values["js"]<=math.log(2)+1e-12
    with torch.no_grad():
        def centered(d):
            return p*(d-(p*d).sum())
        check=dict(forward=p-q,reverse=centered(lp-lq),js=.5*centered(lp-lm))
    outputs={}
    for k,v in values.items():
        g=torch.autograd.grad(v,y,retain_graph=k!="js")[0].detach()
        err=float((g-check[k]).abs().max())
        assert err<1e-10 and float(g.sum().abs())<1e-10 and t.grad is None
        outputs[k]=(float(v.detach()),g,err)
    return outputs


def compare(z,t,a,b,length=None):
    assert a!=b and 0<=min(a,b)<=max(a,b)<z.numel()
    assert length is None or (type(length) is int and length>0)
    scores=vector(z,t)
    p=z.double().softmax(0);q=t.double().softmax(0)
    ref=compute(p,q,a,b,length or 1)
    target=p.clone()
    target[a]-=1
    ce=float(target[b]-target[a])
    assert abs(ce-ref["ce_first"])<1e-12
    base_norm=float(scores["forward"][1].norm())
    result={}
    for method,(loss,g,err) in scores.items():
        norm=float(g.norm())
        # Descend by -g. The contrast is z[new] - z[old], not the probability of winning a full decode.
        gain=float(g[b]-g[a])
        unit=norm>EPS and base_norm>EPS
        scaled=gain*base_norm/norm if unit else None
        mix=(ce/length+gain)/2 if length else None
        matched=(ce/length+scaled)/2 if length and unit else None
        if method=="forward":
            assert abs(gain-ref["kl"])<1e-11
            if length:assert abs(mix-ref["mix_average"])<1e-11
        result[method]=dict(value=loss,norm=norm,gain=gain,mix=mix,matched=matched,error=err,
                  ce_cosine=float(g@target)/float(norm*target.norm()) if unit and float(target.norm())>EPS else None)
    def info(x,prob):
        return dict(new=float(prob[a]),old=float(prob[b]),margin=float(x[a].double()-x[b].double()),
                    top=int(x.argmax()),rank_new=int(torch.count_nonzero(x>x[a]))+1,
                    ties=int(torch.count_nonzero(x==x.max())))
    return dict(p=info(z,p),q=info(t,q),ce=ce/length if length else None,measures=result)


def pairs(first,second):
    assert len(first)==len(second)
    both=[(x,y) for x,y in zip(first,second,strict=True) if x is not None and y is not None]
    return dict(n=len(first),paired=len(both),up=sum(x<0<y for x,y in both),
        down=sum(x>0>y for x,y in both),other=sum(x*y==0 for x,y in both))


def population(group):
    assert group and len({r["i"] for r in group})==len(group)
    conditions={}
    for cond in CONDITIONS:
        data=[r["per"][cond] for r in group]
        tab={}
        for key in ("gain","mix","matched"):
            allsigns={a:[sign(row["measures"][a][key]) for row in data] for a in METHODS}
            if key!="gain" and not any(r["length"] for r in group):continue
            tab[key]={}
            for a,vs in allsigns.items():
                c=Counter(vs)
                tab[key][a]=dict(plus=c[1],minus=c[-1],tie=c[0],missing=c[None],
                    negative=[r["i"] for r,x in zip(group,vs,strict=True) if x==-1],
                    compared=pairs(allsigns["forward"],vs))
        norm={a:statistics.median(d["measures"][a]["norm"] for d in data) for a in METHODS}
        tab.update(median_norm=norm,prefer=sum(d["q"]["margin"]>EPS for d in data),
                   highest=sum(d["q"]["rank_new"]==1 for d in data),
                   old_top=sum(d["p"]["top"]==r["b"] for d,r in zip(data,group,strict=True)),
                   still_old_but_helpful={a:sum(d["q"]["margin"]< -EPS and d["measures"][a]["gain"]>EPS for d in data) for a in METHODS},
                   worse_despite_prefer={a:sum(d["q"]["margin"]>EPS and d["measures"][a]["gain"]< -EPS for d in data) for a in METHODS})
        conditions[cond]=tab
    return dict(n=len(group),denominator=128,questions=len({str(r["q"]) for r in group}),conditions=conditions)


def inspect_row(f,keys,r,truth):
    assert len(set(keys.values()))==4
    tensors={k:f.get_tensor(key) for k,key in keys.items()}
    assert all(t.shape==(152064,) for t in tensors.values())
    score={k:compare(tensors["public"],tensors[k],r["a"],r["b"],r["length"]) for k in CONDITIONS}
    assert all(abs(s["p"]["margin"]-truth["public"])<1e-10 and
               abs(s["q"]["margin"]-truth[k])<1e-10 for k,s in score.items())
    return dict(r,per=score)

def collect_probe(tag,files):
    from .panel import engine
    job=R/tag
    src=job/"result"/"decisions.safetensors"
    meta=read(job/"verified.json")
    assert meta["forward"]==128 and meta["parent"]==BASE and meta["steps"]==0
    capture=job/"payload/probe.jsonl"
    cases=rows(capture)
    from .probe import inputs
    expected=inputs(False) if tag=="probe_fit01" else rows(R/meta["source"]/"data.jsonl")
    assert cases==expected
    verified=read(job/"returned.json")
    assert sha(src)==verified["files"]["result/decisions.safetensors"]
    assert sha(capture)==read(job/"payload/bind.json")["sha"]["probe.jsonl"]
    assert [x["id"] for x in cases]==get_plan()["fit"] and len(cases)==128
    first=tag=="probe_fit01"
    if first:
        verify_probe()
        old=read(R/"direct01/verified.json")
        ref=R/"direct01/details.jsonl"
        assert old["input"]==sha(src) and old["details"]==sha(ref)
        direct={(x["i"],x["test"]):x for x in rows(ref)}
        files.extend([ref,R/"direct01/verified.json"])
    else:
        from .localmath import match
        aux,path=match(tag)
        assert path==src
        files.append(job/"measured.jsonl")
    prob=job/"result/probabilities.jsonl"
    assert sha(prob)==verified["files"]["result/probabilities.jsonl"]
    files.extend([src,capture,prob,job/"verified.json",job/"returned.json",job/"payload/bind.json"])
    data=[];seen=set()
    with safe_open(src,framework="pt",device="cpu") as f:
        for i,(x,y) in enumerate(zip(cases,rows(prob),strict=True)):
            assert i==x["i"]==y["i"] and x["id"]==y["id"]
            for e,t in zip(x["eligible"],y["positions"],strict=True):
                name=e["name"];a=e["a"][0];b=e["b"][0];k=e["k"]
                assert e["name"]==t["name"] and b==x["old"][k]==t["b"]!=a==t["a"] and k==t["k"]
                assert all(t["conditions"][c]["index"]==len(y["prompts"][c])+k-1 for c in ("public",*CONDITIONS))
                keys={c:f"{i}_{name}_{c}" for c in ("public",*CONDITIONS)}
                assert not seen.intersection(keys.values())
                seen.update(keys.values())
                info=dict(i=i,q=x["question"],test=name,k=k,a=a,b=b,kind=x.get("kind"),length=len(e["a"]) if name=="action" else None,
                          old=engine().decode([b]),new=engine().decode([a]))
                truth={c:float(f.get_tensor(v)[a].double()-f.get_tensor(v)[b].double()) for c,v in keys.items()}
                for c in keys:assert abs(truth[c]-t["conditions"][c]["delta"])<1e-4
                row=inspect_row(f,keys,info,truth)
                kd=row["per"]["feedback"]["measures"]["forward"]
                if first:
                    d=direct.pop((i,name))
                    assert (a,b,k,len(e["a"]))==(d["a"],d["b"],d["k"],d["n"])
                    assert abs(kd["gain"]-d["kl"])<1e-11
                    if name=="action":assert abs(kd["mix"]-d["mix_average"])<1e-11
                else:
                    assert name=="relation" and abs(kd["gain"]-aux[i]["kd"])<1e-11
                data.append(row)
        assert set(f.keys())==seen
    if first:
        assert not direct and Counter(r["test"] for r in data)==dict(action=36,local=6)
    else:assert len(data)==21
    return data


def collect_online(tag,files):
    from .replay_math import spec,anchor
    tagdir=R/tag
    table,work=anchor("live01")
    meta=read(tagdir/"verified.json")
    src=tagdir/"result/positions.safetensors"
    results=tagdir/"measured.jsonl"
    assert meta["steps"]==0 and meta["spec"]==spec() and meta["forward"]==128
    assert sha(src)==meta["logits"]==read(tagdir/"returned.json")["files"]["result/positions.safetensors"]
    assert meta["row"]==sha(results) and meta["pairs"]==sum(1 for t in table if t.get("data"))
    data=[]
    files.extend([src,results,R/"live01/table.jsonl",tagdir/"verified.json",tagdir/"returned.json"])
    with safe_open(src,framework="pt",device="cpu") as f:
        for x in rows(results):
            s=x["score"]
            i=x["i"];k=x["k"];w=x["which"];t=table[i]
            assert t["data"][w]["new"]==x["new"] and t["data"][w]["old"]==x["old"]
            assert work[i]["path"][:k]==work[i]["cuts"][w] or not x["covered"]
            info=dict(i=i,q=x["q"],test="live_"+w,k=k,a=x["new"],b=x["old"],length=None,
                      old=x["before"],new=x["after"],approved=x["approved"],covered=x["covered"],same=x["same"])
            keys={c:f"teacher_{c}_{w}_{i}" for c in CONDITIONS}
            keys["public"]=f"base_public_{w}_{i}"
            truth={c:s[c if c!="public" else "base"]["margin"] for c in keys}
            data.append(inspect_row(f,keys,info,truth))
    assert len(data)==2*meta["pairs"]
    return data


def run(tag,*extra):
    assert re.fullmatch("directions[0-9]+",tag)
    assert len(extra) in (0,2)
    dest=R/tag
    dest.mkdir()
    torch.set_num_threads(1)
    files=[R/"plan.json",R/"probe.jsonl",PROTOCOL,Path(__file__),Path(__file__).with_name("counterfactual.py")]
    data=collect_probe("probe_fit01",files)
    if extra:
        a,b=extra
        assert re.fullmatch("relation_fit[0-9]+",a) and re.fullmatch("mathcheck_fit[0-9]+",b)
        data+=collect_probe(a,files)
        data+=collect_online(b,files)
    groups={k:[r for r in data if r["test"]==k] for k in sorted(set(r["test"] for r in data))}
    ids=lambda k:{x["i"] for x in groups[k]}
    assert ids("local")<=ids("action")
    if extra:assert not ids("action")&ids("relation") and ids("live_splice")==ids("live_local")
    stats={k:population(group) for k,group in groups.items()}
    if extra:
        old=read(R/"directions01/verified.json")
        assert all(stats[k]==old["stats"][k] for k in ("action","local"))
        files.append(R/"directions01/verified.json")
    errors=[m["error"] for d in data for c in d["per"].values() for m in c["measures"].values()]
    lines(dest/"cases.jsonl",data)
    assert rows(dest/"cases.jsonl")==data
    dump(dest/"verified.json",dict(stats=stats,files={str(p):sha(p) for p in files},device="cpu",dtype="float64",
        sha=sha(dest/"cases.jsonl"),fit=0,forward=0,dev=0,api=0,steps=0,from_panel=128,base=BASE,eps=EPS,max_error=max(errors),
        grad_checks=len(errors),vocab=152064,torch=torch.__version__,source="fixed_420_SFT_only"))
    print({k:{a:(v["plus"],v["minus"],v["tie"]) for a,v in t["conditions"]["feedback"]["gain"].items()} for k,t in stats.items()})


if __name__=="__main__":
    hidden()
    run(*sys.argv[1:])
