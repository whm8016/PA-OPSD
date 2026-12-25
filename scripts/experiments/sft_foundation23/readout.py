"""Deterministic budget extension and diagnosis substitution with unchanged inputs reused."""
import sys
from .common import *

def old(variant):
    if variant=="V4":
        root=V4
        orig=root/"generate/responses.jsonl"
        dev=V/"pack01/v4/dev.jsonl"
        assert sha(orig)==read(root.parent/"checked.json")["outputs"]
        assert sha(dev)==read(root.parent/"config.json")["files"]["dev.jsonl"]
        pin=V4_SHA
    else:
        assert variant=="A"
        root=A
        orig=root/"responses.jsonl"
        dev=O/"probe02/dev.jsonl"
        assert sha(orig)==read(root.parent/"verified.json")["sha"]
        assert sha(dev)==read(O/"probe02/manifest.json")["dev_sha"]
        pin=A_SHA
    assert sha(root/"adapter/adapter_model.safetensors")==pin
    return root/"adapter",rows(dev),rows(orig),pin

def run(out,variant,port,limit=384):
    uuid=bind(port)
    adapter,dev,prev,pin=old(variant)
    ref=gold()
    assert len(dev)==len(prev)==len(ref)==140
    table,queue=[],[]
    for i,(x,y) in enumerate(zip(dev,prev,strict=True),1):
        assert x["id"]==y["id"] and prompt(x["public"])==y["prompt"] and x["prediction"]==y["prediction"]
        assert 0<len(y["tokens"])<=192 and (len(y["tokens"])==192 or y["tokens"][-1] in EOS)
        t=dict(x,i=i,arm="public",prompt=y["prompt"])
        table.append(t)
        if y["tokens"][-1] not in EOS:
            queue.append(t)
    n=len(queue)
    assert n==(6 if variant=="V4" else 23)
    for i,x in enumerate(dev,1):
        w=oracle(x,ref[x["id"]])
        t=dict(w,i=i,arm="oracle",prompt=prompt(w["public"]))
        table.append(t)
        if w!=x:
            queue.append(t)
    assert len(queue)-n==(29 if variant=="V4" else 59)
    save(out/"all.jsonl",table)
    save(out/"original.jsonl",prev)
    dump(out/"plan.json",dict(variant=variant,port=port,uuid=uuid,n=140,changed=len(queue)-n,capped=n,adapter=pin,
        limit=limit,code=sha(Path(__file__)),data=sha(out/"all.jsonl"),previous=sha(out/"original.jsonl")))
    initial=[t for t in table[:140] if t not in queue][:2]
    smoke=[queue[0],*initial,queue[n]]
    got={}
    def key(x):
        return x["arm"],x["i"]
    for kind,tasks in [("probe",smoke),("full",[t for t in queue if t not in smoke])]:
        name=out.name+"_"+kind
        p=out/kind
        p.mkdir()
        save(p/"public.jsonl",tasks)
        cfg=dict(base=BASE,adapter=pin,config=sha(adapter/"adapter_config.json"),entry=sha(SRC/"forward.py"),
                 limit=limit,batch=1,updates=0,variant=variant,data=sha(p/"public.jsonl"))
        dump(p/"config.json",cfg)
        files={"public.jsonl":p/"public.jsonl","config.json":p/"config.json","forward.py":SRC/"forward.py"}
        cmd=(ENV if variant=="A" else "")+f"{gpu.PY} -B -u forward.py {gpu.BASE} {gpu.OLD} {remote(adapter)}"
        print(name,len(tasks),flush=True)
        dest=gpu.launch(port,name,files,cmd)
        st=read(dest/"stats.json")
        assert st["updates"]==st["trainable"]==0 and st["before"]==st["after"] and st["adapter"]==pin
        assert set(st["stops"])==EOS and st["limit"]==limit and st["n"]==len(tasks)
        for t,y in zip(tasks,rows(dest/"responses.jsonl"),strict=True):
            assert all(t[k]==y[k] for k in ["arm","id","i","prediction","prompt"])
            assert y["content"].strip() and engine().decode(y["tokens"],skip_special_tokens=True)==y["content"]
            if t["arm"]=="public":
                old_tokens=prev[t["i"]-1]["tokens"]
                assert y["tokens"][:len(old_tokens)]==old_tokens,("budget prefix mismatch",t["i"])
            got[key(y)]=y
        dump(p/"verified.json",dict(n=len(tasks),sha=sha(dest/"responses.jsonl"),frozen=True))
    joined=[]
    for t in table:
        i=t["i"]
        y=got.get(key(t))
        source="new"
        if y is None:
            if t["arm"]=="public":
                y=prev[i-1]
                assert y["tokens"][-1] in EOS
                source="same_eos_192"
            else:
                y=joined[i-1]
                source="same_public"
        assert t["prompt"]==y["prompt"] and t["prediction"]==y["prediction"] and t["id"]==y["id"]
        joined.append(dict(t,content=y["content"],tokens=y["tokens"],stopped=y["tokens"][-1] in EOS,source=source))
    for arm in ["public","oracle"]:
        rr=[r for r in joined if r["arm"]==arm]
        save(out/(arm+".jsonl"),rr)
        print(arm,len(rr),sum(t["stopped"] for t in rr),flush=True)
    dump(out/"verified.json",dict(n=140,new=len(got),changed=len(queue)-n,prefix=n,
        public=sha(out/"public.jsonl"),oracle=sha(out/"oracle.jsonl"),limit=limit))
if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
