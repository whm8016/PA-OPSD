"""Independent re-read of each actual branch and six earlier minimal mathematical edits."""
from collections import defaultdict
import statistics,shutil,sys,re
from . import R, P, BASE, SRC, UUID, ARMS, read, rows, sha, dump, lines, hidden
from .panel import common, bind, get_plan
from .launch import run
from .compare import summary, bootstrap
from ..expert21 import prompt

PROTOCOL=R/"撤提示复核约定.md"
ALL=("base","ce","kl","mix")
def cases(labels,smoke,more=None):
    original=rows(R/"probe.jsonl")
    extra={}
    if more:
        from .localmath import match
        extra,_=match(more)
    items=[]
    # Do not put the reference answer, reason, or old teacher text in the remote inputs.
    for x in original[:4 if smoke else 128]:
        i=x["i"]
        row=dict(i=i,id=x["id"],public=x["public"],anchor=x["old"][:3],cuts=[])
        for c in x["eligible"]:
            k=c["k"]
            row["cuts"].append(dict(num=len(row["cuts"]),pre=x["old"][:k],a=c["a"][0],b=c["b"][0],
                  sources=[c["name"]]))
        if i in extra:
            t=extra[i]
            assert not row["cuts"] and t["b"]==x["old"][t["k"]] and t["q"]==x["question"]
            row["cuts"].append(dict(num=0,pre=x["old"][:t["k"]],a=t["a"],b=t["b"],sources=["relation"]))
        items.append(row)
    src={}
    for label in labels:
        m=re.fullmatch(r"(ce|kl|mix)_(smoke|fit)[0-9]+",label)
        assert m and (m[2]=="smoke")==smoke and m[1] not in src
        arm=m[1];job=R/label
        v=read(job/"verified.json")
        assert v["fit"]==len(items) and v["unmodified_teacher"]==BASE and v["smoke"]==smoke
        assert v["key"]==arm and v["reloaded"] and v["detail"]==sha(job/"detail.jsonl")
        ret=read(job/"returned.json")
        files={k:sha(job/"result/adapter"/k) for k in ("adapter_model.safetensors","adapter_config.json")}
        assert files["adapter_model.safetensors"]==v["student"]
        assert all(ret["files"]["result/adapter/"+k]==h for k,h in files.items())
        assert ret["files"]["result/rollouts.jsonl"]==sha(job/"result/rollouts.jsonl")
        src[arm]=dict(folder=label,files=files)
        for x,r,t in zip(items,rows(job/"result/rollouts.jsonl"),rows(job/"detail.jsonl"),strict=True):
            assert x["id"]==r["id"]==t["id"] and r["prompt"]==prompt(x["public"])
            if not t["accepted"]:continue
            k=t["cut"];a=t["new"];b=t["old"]
            assert k==r["k"] and r["tokens"][:k]==r["gold"][:k]
            assert (a,b)==(r["gold"][k],r["tokens"][k]) and a!=b
            ref=(r["tokens"][:k],a,b)
            for c in x["cuts"]:
                if (c["pre"],c["a"],c["b"])==ref:
                    c["sources"].append(arm)
                    break
            else:x["cuts"].append(dict(num=len(x["cuts"]),pre=ref[0],a=a,b=b,sources=[arm]))
    assert set(src)==set(ARMS)
    if not smoke:
        assert [x["id"] for x in items]==get_plan()["fit"]
        assert sum("action" in y["sources"] for x in items for y in x["cuts"])==36
        assert sum("local" in y["sources"] for x in items for y in x["cuts"])==6
    return items,src

def pack(job,labels,smoke,more=None):
    data,src=cases(labels,smoke,more)
    p=common(job)
    boot=(P/"gpu.py").read_text("utf8").split("@torch.inference_mode()")[0]
    (p/"boot.py").write_bytes(boot.encode())
    shutil.copyfile(SRC/"revisit_gpu.py",p/"gpu.py")
    lines(p/"inputs.jsonl",data)
    return bind(p,arm="revisit",models=src,uuid=UUID,smoke=smoke,protocol=sha(PROTOCOL),more=more,
                supplemental=sha(R/more/"verified.json") if more else None)

def effects(records,ids,source):
    selected=[x for x in records if (source=="union" and set(x["sources"])&set(ARMS)) or source in x["sources"]]
    out={}
    for key in ALL[1:]:
        vals=defaultdict(list)
        for z in selected:
            vals[z["i"]].append(z["margins"][key]-z["margins"]["base"])
        use=sorted(vals)
        avg=[statistics.mean(vals[i]) for i in use]
        all128=[statistics.mean(vals[i]) if i in vals else 0. for i in range(len(ids))]
        out[key]=dict(positions=len(selected),people=len(avg),conditional=summary(avg),
          ci=bootstrap(avg,[ids[i] for i in use]) if avg else None,
          all=summary(all128),ci_all=bootstrap(all128,ids),
          initial=sum(z["margins"]["base"]>0 for z in selected),
          preferred=sum(z["margins"][key]>0 for z in selected),
          fixed=sum(z["margins"]["base"]<=0<z["margins"][key] for z in selected),
          lost=sum(z["margins"][key]<=0<z["margins"]["base"] for z in selected))
    return out

def validate(job):
    import torch
    torch.set_num_threads(1)
    from safetensors import safe_open
    c=read(job/"payload/bind.json")
    assert c["sha"]["gpu.py"]==sha(SRC/"revisit_gpu.py") and c["protocol"]==sha(PROTOCOL)
    labels=[v["folder"] for v in c["models"].values()]
    more=c.get("more")
    items,ad=cases(labels,c["smoke"],more)
    assert rows(job/"payload/inputs.jsonl")==items and ad==c["models"]
    v=job/"result";done=read(v/"done.json")
    assert done["models"]==ad and done["steps"]==done["gradients"]==0 and done["teacher"]==BASE
    by={k:rows(v/(k+".jsonl")) for k in ALL}
    assert done["n"]==len(items) and all(len(ls)==len(items) for ls in by.values())
    rec=[];seen=set();old=0;anchors={}
    origin=R/"probe_fit01/result/decisions.safetensors"
    with safe_open(v/"positions.safetensors",framework="pt",device="cpu") as f,safe_open(origin,framework="pt",device="cpu") as ref:
        for x in items:
            i=x["i"]
            for k,ls in by.items():
                z=ls[i]
                assert (z["i"],z["id"],z["prompt"])==(i,x["id"],prompt(x["public"]))
                assert z["base_kl"]>-1e-5 and len(z["positions"])==len(x["cuts"])
            for t in x["cuts"]:
                a,b=t["a"],t["b"]
                margins={}
                for k,ls in by.items():
                    u=ls[i]["positions"][t["num"]]
                    assert u["index"]==len(ls[i]["prompt"])+len(t["pre"])-1
                    name=f'{k}_{i}_{t["num"]}'
                    assert u["name"]==name
                    g=f.get_tensor(name)
                    assert g.numel()==152064 and g.isfinite().all()
                    seen.add(name)
                    assert u["top"]==g.argmax().item()
                    assert float(g[a])==u["new"] and float(g[b])==u["old"]
                    margins[k]=float(g[a])-float(g[b])
                    assert margins[k]==u["margin"]
                    if k=="base":
                        for key in ("action","local"):
                            if key in t["sources"]:
                                assert torch.equal(g,ref.get_tensor(f"{i}_{key}_public"))
                                old+=1
                rec.append(dict(i=i,id=x["id"],num=t["num"],sources=t["sources"],k=len(t["pre"]),a=a,b=b,margins=margins))
        assert seen==set(f.keys()) and len(seen)==done["records"]
    extra=0
    if more:
        from .localmath import match
        assert c["supplemental"]==sha(R/more/"verified.json")
        pairs,path=match(more)
        with safe_open(v/"positions.safetensors",framework="pt",device="cpu") as f,safe_open(path,framework="pt",device="cpu") as ref:
            for t in rec:
                if "relation" not in t["sources"]: continue
                i=t["i"]
                assert t["margins"]["base"]==pairs[i]["public"]
                assert torch.equal(f.get_tensor(f"base_{i}_{t['num']}"),ref.get_tensor(f"{i}_relation_public"))
                extra+=1
        if not c["smoke"]:assert extra==len(pairs)==21
    for arm,ls in by.items():
        anchors[arm]=dict(n=len(ls),mean=statistics.mean(z["base_kl"] for z in ls),
                            changes=sum(t["anchor_top"]!=z["anchor_top"] for t,z in zip(by["base"],ls,strict=True)))
    if not c["smoke"]: assert old==42
    ids=[t["question"] for t in rows(R/"probe.jsonl")][:len(items)]
    result={k:effects(rec,ids,k) for k in ["union","action","local",*ARMS]}
    if more:
        result["relation"]=effects(rec,ids,"relation")
    lines(job/"margins.jsonl",rec)
    meta=dict(labels=labels,technical=c["smoke"],api=0,steps=0,dev=0,fit=0,forward=len(items),anchors=anchors,
              rows=sha(job/"margins.jsonl"),prior_match=old,logits=len(seen),effects=result,seconds=done["seconds"],
              supplementary_match=extra,more=more)
    dump(job/"verified.json",meta)
    print(job.name,len(items),old,len(seen),flush=True)
    return meta

def main(tag,labels):
    assert re.fullmatch("revisit_(smoke|fit)[0-9]+",tag)
    more=None
    if len(labels)==4:
        labels,more=labels[:3],labels[3]
        assert re.fullmatch(r"relation_fit[0-9]+",more)
    smoke="_smoke" in tag
    job=R/tag
    cfg=read(job/"payload/bind.json") if job.exists() else pack(job,labels,smoke,more)
    assert cfg.get("more")==more and cfg["models"]==cases(labels,smoke,more)[1] and cfg["protocol"]==sha(PROTOCOL)
    assert cfg["sha"]["gpu.py"]==sha(SRC/"revisit_gpu.py")
    if not smoke:
        pilot=R/tag.replace("_fit","_smoke")
        v=read(pilot/"verified.json")
        p=read(pilot/"payload/bind.json")
        assert v["technical"] and v["forward"]==4 and v["logits"]>0 and p["uuid"]==UUID
        assert p.get("more")==more and p.get("supplemental")==cfg.get("supplemental")
        assert all(p["sha"][f]==cfg["sha"][f] for f in ("gpu.py","boot.py","code.zip"))
        assert all(sha(pilot/f)==v for f,v in read(pilot/"returned.json")["files"].items())
    run(job,4500)
    validate(job)

if __name__=="__main__":
    hidden()
    main(sys.argv[1],sys.argv[2:])
