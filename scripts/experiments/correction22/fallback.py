"""Pinned erroneous demonstration pairs. Every member also contributes a full-sequence likelihood."""
import math,re,statistics,sys,shutil
from . import R,P,BASE,UUID,SRC,read,rows,lines,dump,sha,hidden,ARMS
from .panel import get_plan,common,bind
from .data import make_fit
from .launch import run
from .revisit import cases
from .compare import summary,bootstrap
from ..expert21 import encode,engine,prompt,EOS

NOTE=R/"备用稿复查约定.md"
DEMOS=R/"demoaudit01"
PAIRS={
    5:("如果已经画了3条，那剩下两条边就都不能画","如果已经画了3条，那剩下一条边就不能画"),
    41:("30除以人数，余数应该是5","30除以人数，余数应该是0"),
    50:("这两份合起来一共是60","这六份合起来一共是60"),
    61:("每棵树旁边必须搭一个帐篷","每个帐篷必须搭在树旁边"),
    73:("每棵树旁边必须且只能有一个帐篷","每个帐篷必须搭在树旁边"),
    77:("（1,11）和（11,1）算同一种装法","（2,10）和（10,2）算同一种装法"),
    83:("比如把斜边当成了底","比如把斜边当成了高"),
    106:("都是已知面积和一条边，求另一条边上的高","都要用底与对应的高相乘求面积的关系"),
    110:("那这个空位就“必须”有帐篷","那这个空位也未必有帐篷"),
    124:("所以除数最小是2，对吗","所以除数最小是4，对吗"),
}
SMOKE=(0,5,41,106)  # the same frozen 128 contain this technical subset, no learning
def contrast(s,pair):
    a,b=pair
    assert s.count(a)==1 and a!=b
    y=encode(s);other=s.replace(a,b);alt=encode(other)
    k=next(j for j,(u,v) in enumerate(zip(y,alt)) if u!=v)
    decode=lambda ids:engine().decode(ids,skip_special_tokens=False)
    assert decode(y)==s and decode(alt)==other and y[:k]==alt[:k]
    pre=decode(y[:k])
    assert s.startswith(pre) and other.startswith(pre)
    assert len(pre)<s.index(a)+len(a) and len(pre)<s.index(a)+len(b)
    return dict(k=k,a=alt[k],b=y[k],before=a,after=b,prefix=pre,old=decode([y[k]]),new=decode([alt[k]]))

def source():
    mark=rows(DEMOS/"targets.jsonl")
    assert read(DEMOS/"verified.json")["raw"]==sha(DEMOS/"targets.jsonl")
    assert {x["i"] for x in mark if x["error"]}==set(PAIRS)
    work=[];table=[]
    for i,(x,m) in enumerate(zip(make_fit(),mark,strict=True)):
        assert x["i"]==m["i"]==i and m["id"]==x["id"] and m["reply"]==x["content"]
        c=contrast(m["reply"],PAIRS[i]) if i in PAIRS else None
        if c:table.append(dict(i=i,id=x["id"],q=m["qid"],image=m["image"],why=m["why"],**c))
        y=encode(m["reply"])+[EOS]
        assert len(y)==m["ntokens"] and EOS not in y[:-1]
        work.append(dict(i=i,id=x["id"],q=m["qid"],public=x["public"],teacher=x["teacher"],
                         text=m["reply"],seq=y,k=c["k"] if c else None))
    assert [x["id"] for x in work]==get_plan()["fit"] and len(table)==10
    assert sum(len(x["seq"]) for x in work)==22570
    return work,table

def metadata():
    return dict(protocol=sha(NOTE),plan=sha(R/"plan.json"),check=sha(DEMOS/"verified.json"),
        implementation={k:sha(SRC/k) for k in ("fallback.py","revisit_gpu.py","fallback_gpu.py","revisit.py")})

def freeze(tag):
    assert tag.isalnum()
    dest=R/tag
    dest.mkdir()
    data,pairs=source()
    lines(dest/"pairs.jsonl",pairs);lines(dest/"data.jsonl",data)
    info=dict(steps=0,api=0,n=len(data),cuts=len(pairs),data=sha(dest/"data.jsonl"),
        pairs=sha(dest/"pairs.jsonl"),frozen=metadata())
    dump(dest/"verified.json",info)
    for t in pairs:print(t["i"],t["q"],t["k"],t["prefix"][-13:],t["old"],t["new"],flush=True)

def pinned(tag):
    assert tag.isalnum()
    d=R/tag
    m=read(d/"verified.json")
    assert metadata()==m["frozen"]
    assert sha(d/"data.jsonl")==m["data"] and sha(d/"pairs.jsonl")==m["pairs"]
    data,pairs=source()
    assert rows(d/"data.jsonl")==data and rows(d/"pairs.jsonl")==pairs
    return data,pairs

def paths(models,data,technical):
    paths={}
    for arm,spec in models.items():
        d=R/spec["folder"]
        cfg=read(d/"verified.json")
        assert cfg["smoke"]==technical and cfg["key"]==arm
        fp=d/"result/rollouts.jsonl"
        assert sha(fp)==read(d/"returned.json")["files"]["result/rollouts.jsonl"]
        items=rows(fp)
        assert len(items)==(4 if technical else 128)
        paths[arm]={}
        for j,e in enumerate(items):
            x=data[j]
            assert x["id"]==e["id"] and x["i"]==e["i"] and e["prompt"]==prompt(x["public"])
            if not e["accepted"]:assert x["seq"]==e["gold"] and e["teacher"]==prompt(x["teacher"])
            k=x["k"]
            ce=bool(e["ce"]) and not e["accepted"]
            # An accepted CE can start late and a KL can be supported on only one prefix.
            def covered(seq,kind):
                return bool(k is not None and e[kind] and e["k"]<=k<len(seq) and seq[:k]==x["seq"][:k])
            cue=covered(e["gold"],"ce")
            old=cue and x["seq"][k]==e["gold"][k]
            kd=covered(e["kl_path"],"kl")
            if k is not None and ce:assert old
            paths[arm][j]=dict(fallback_ce=ce,edited=e["accepted"],ce_here=cue,ce_old=old,kl_here=kd,
                same_teacher=kd and e["teacher"]==prompt(x["teacher"]))
    return paths

def package(d,tag,labels,sm):
    work,pairs=pinned(tag)
    subset=[work[i] for i in SMOKE] if sm else work
    _,models=cases(labels,sm)
    if not d.exists():
        p=common(d)
        (p/"boot.py").write_bytes((P/"gpu.py").read_text("utf8").split("@torch.inference_mode()")[0].encode())
        shutil.copyfile(SRC/"fallback_gpu.py",p/"gpu.py")
        shutil.copyfile(SRC/"revisit_gpu.py",p/"revisit_gpu.py")
        lines(p/"inputs.jsonl",subset)
        bind(p,arm="demo_measure",source=tag,smoke=sm,uuid=UUID,models=models,
             pinned=sha(R/tag/"verified.json"))
    c=read(d/"payload/bind.json")
    assert c["uuid"]==UUID and c["smoke"]==sm and c["models"]==models
    assert c["source"]==tag and c["pinned"]==sha(R/tag/"verified.json")
    assert c["sha"]["gpu.py"]==sha(SRC/"fallback_gpu.py")
    assert c["sha"]["revisit_gpu.py"]==sha(SRC/"revisit_gpu.py")
    assert rows(d/"payload/inputs.jsonl")==subset
    if not sm:
        pilot=R/d.name.replace("_fit","_smoke")
        ok=read(pilot/"verified.json")
        short=read(pilot/"payload/bind.json")
        assert ok["technical"] and ok["forward"]==4 and ok["cuts"]==3
        assert short["pinned"]==c["pinned"] and short["uuid"]==UUID and short["smoke"]
        assert all(short["sha"][k]==c["sha"][k] for k in c["sha"] if k!="inputs.jsonl")
        assert all(sha(pilot/f)==v for f,v in read(pilot/"returned.json")["files"].items())
    return subset,{x["i"]:x for x in pairs},paths(models,work,sm)

def stats(items):
    records=[x for x in items if x["spot"]]
    assert len(records)==10
    out={}
    for arm in ("base","teacher",*ARMS):
        score=[x["nll"][arm] for x in items]
        cuts=[x["spot"]["scores"][arm]["margin"] for x in records]
        shift=[m-x["spot"]["scores"]["base"]["margin"] for m,x in zip(cuts,records,strict=True)]
        data=dict(mean_nll=statistics.mean(score),cuts=summary(cuts),shift=summary(shift),
                  ci=bootstrap(shift,[x["q"] for x in records]),
                  positive_to_negative=sum(m<=0<m-d for m,d in zip(cuts,shift)),
                  negative_to_positive=sum(m>0>=m-d for m,d in zip(cuts,shift)))
        if arm in ARMS:
            for key in ("fallback_ce","ce_here","ce_old","kl_here","same_teacher"):
                data[key]=[x["i"] for x in records if x["supervision"][arm][key]]
            for use in (True,False):
                group=[x for x in items if x["supervision"][arm]["fallback_ce"]==use]
                data["used" if use else "unused"]=summary(x["nll"][arm]-x["nll"]["base"] for x in group)
        out[arm]=data
    return out

def verify(job,subset,lookup,paths_by_arm):
    import torch
    from safetensors import safe_open
    torch.set_num_threads(1)
    d=job/"result"
    cfg=read(job/"payload/bind.json")
    done=read(d/"done.json")
    assert (done["n"],done["steps"],done["gradients"])==(len(subset),0,0)
    assert done["models"]==cfg["models"] and done["teacher"]==BASE and done["deterministic"]
    by={a:rows(d/(a+".jsonl")) for a in ("base","teacher",*ARMS)}
    assert all(len(v)==len(subset) for v in by.values())
    measures=[];keys=set();differences=[]
    sm=cfg["smoke"]
    with safe_open(d/"positions.safetensors",framework="pt",device="cpu") as f:
        for j,x in enumerate(subset):
            i=x["i"];scores={};nll={}
            for a,v in by.items():
                y=v[j];p=prompt(x["teacher" if a=="teacher" else "public"])
                assert y["id"]==x["id"] and i==y["i"] and p==y["prompt"] and y["sequence"]==x["seq"]
                assert y["first"]==len(p)-1 and y["last"]==len(p)+len(x["seq"])-2
                assert len(y["scores"])==len(x["seq"]) and all(math.isfinite(r) and r<=0 for r in y["scores"])
                nll[a]=-statistics.mean(y["scores"])
                if x["k"] is None:
                    assert y["spot"] is None
                    continue
                t=lookup[i];k=t["k"];u=y["spot"]
                assert k==x["k"]==u["k"] and x["seq"][k]==t["b"]==u["old"] and t["a"]!=t["b"]
                key=f"{a}_{i}"
                assert u["index"]==len(p)+k-1 and u["key"]==key
                g=f.get_tensor(key).double();full=f.get_tensor(key+"_full").double()
                keys.update([key,key+"_full"])
                assert g.shape==full.shape==(152064,) and g.isfinite().all() and full.isfinite().all()
                assert abs(float(full.log_softmax(-1)[t["b"]])-y["scores"][k])<1e-4
                diff=float((g-full).abs().max())
                assert abs(diff-u["max_diff"])<1e-5
                differences.append(diff)
                a1,b1=t["a"],t["b"]
                prob=g.softmax(0)
                scores[a]=dict(margin=float(g[a1]-g[b1]),full=float(full[a1]-full[b1]),
                    p_new=float(prob[a1]),p_old=float(prob[b1]),max_abs=diff,top=int(g.argmax()))
            measures.append(dict(i=i,q=x["q"],id=x["id"],nll=nll,tokens=len(x["seq"]),
               supervision=None if sm else {a:x2[i] for a,x2 in paths_by_arm.items()},
               spot=dict(**lookup[i],scores=scores) if scores else None))
        assert keys==set(f.keys()) and len(keys)==done["records"]==(30 if sm else 100)
    lines(job/"measured.jsonl",measures)
    save=dict(source=cfg["source"],models=cfg["models"],technical=sm,forward=len(subset),fit=0,steps=0,dev=0,
        cuts=len(keys)//10,max_shape_gap=max(differences),seconds=done["seconds"],api=0,
        pairs=sha(job/"measured.jsonl"),raw=sha(d/"positions.safetensors"),stats={} if sm else stats(measures))
    dump(job/"verified.json",save)
    print(job.name,len(subset),len(keys),save["max_shape_gap"],save["stats"],flush=True)

if __name__=="__main__":
    hidden()
    op,tag,*args=sys.argv[1:]
    if op=="freeze":freeze(tag)
    elif op=="run":
        label,*runs=args
        assert re.fullmatch(r"fallback_(smoke|fit)[0-9]+",label)
        folder=R/label
        a=package(folder,tag,runs,"_smoke" in label)
        run(folder,4500)
        verify(folder,*a)
    else:raise ValueError(op)
