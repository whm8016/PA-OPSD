"""Greedy deployment on held people. No reference answers, cases or teacher notes."""
import json,time
import torch
from gpu_shared import execute,append,initialize,parameters,signature,fixed_versions,save,read
from deploy import generate,assign

def run(out,base,adapter):
    net,tok,spec,cfg,static=initialize(out,base,adapter,False)
    assert not cfg["training"] and cfg["trainable"]==0 and not spec["do_sample"]
    assert spec["limit"]==192 and spec["repetition_penalty"]==1.05
    xs=[json.loads(r) for r in read("public.jsonl").splitlines()]
    assert [x["i"] for x in xs]==spec["ids"]
    assert all(set(x)=={"i","q","public","prompt","prediction"} for x in xs)
    start=time.time()
    matched={}
    for label,m in spec["models"].items():
        if m is None:
            assert not matched and label=="base"
            expected=spec["snapshot"]
        else:
            assign(net,m)
            expected=m["weights"]
        assert signature(net)==expected and not any(t.requires_grad or t.grad is not None for t in net.parameters())
        generate(net,tok,xs,cfg,label,out/"replies.jsonl",spec["batch"])
        assert signature(net)==expected and static==fixed_versions(net)
        assert not any(t.requires_grad or t.grad is not None for t in net.parameters())
        matched[label]=expected
        save(out/"progress.json",matched)
    save(out/"done.json",dict(steps=0,api=0,n=len(xs)*len(matched),models=matched,
                   fixed=spec["snapshot"],elapsed=time.time()-start,peak=torch.cuda.max_memory_allocated()))

if __name__=="__main__":
    execute(run)
