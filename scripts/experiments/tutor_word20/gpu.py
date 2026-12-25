"""Use the previously verified, right-padded causal score kernel with complete continuations."""
from pathlib import Path
from zipfile import ZipFile
import os, sys, json, time
import torch
if __package__:
    from ..tutor_transfer20 import gpu as fixed
else:
    import core as fixed

def split(x):
    for part in (slice(0,8),slice(8,None)):
        v={"id":x["id"]}
        for g in ("orig","swap"):
            v[g]={**x[g],"queries":x[g]["queries"][part]}
        yield v

def main():
    start=time.time()
    out=Path("result")
    out.mkdir()
    cfg=fixed.read("bind.json")
    assert cfg["steps"]==cfg["api"]==0 and cfg["kind"]=="probe"
    assert __debug__ and cfg["seed"]==42 and os.environ["CUBLAS_WORKSPACE_CONFIG"]==":4096:8"
    for k,h in cfg["sha"].items():
        assert fixed.sha(k)==h
    with ZipFile("code.zip") as z:
        assert all(".." not in n and not Path(n).is_absolute() and n.endswith(".py") for n in z.namelist())
        z.extractall()
    from transformers import AutoTokenizer
    from scripts.experiments.study_cards.plan_a import train as tr,warm
    from scripts.experiments.action_distillation.mlp import reduce_mlp_peak
    from scripts.experiments.action_distillation.provenance import verified_base
    model,parent=map(Path,sys.argv[1:])
    assert warm.validate(parent)==cfg["parent"] and torch.cuda.is_bf16_supported()
    base=verified_base(Path("."),model)
    assert base["base_revision"]==cfg["revision"] and len(base["verified"])==9
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    assert tok.eos_token_id==151645
    data=[json.loads(l) for l in Path("panel.jsonl").read_text("utf8").splitlines()]
    assert len(data)==85
    for x in data:
        for g in ("orig","swap"):
            assert tr.op.ids(tok,x[g]["public"])==x[g]["prompt"]
            for u in x[g]["queries"]:
                assert tok.encode(u["text"],add_special_tokens=False)==u["pre"]+u["target"]
        assert len(x["orig"]["queries"])==12 and x["orig"]["queries"]==x["swap"]["queries"]
    def tokens(part):
        seq,_,_=fixed.prepare(part,151645)
        return len(seq)*len(seq[0])
    peak=max((part for r in data for part in split(r)),key=tokens)
    if cfg["smoke"]:data=data[:4]
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    net=tr.op.baseline.new_student(model)
    reduce_mlp_peak(net,training_only=True)
    warm.initialize(net,parent)
    warm.audit(net,parent,initial=True)
    dev=next(net.parameters()).device
    assert dev.type=="cuda"
    stamps=[]
    for v in cfg["arms"]:
        k=v["key"]
        src=fixed.load_weights(net,tr,warm,parent,v)
        if cfg["smoke"]:
            seq,_,left=fixed.prepare(peak,151645)
            assert len(seq)==16
            temp=fixed.forward(net,dev,seq,left)
            assert torch.isfinite(temp).all().item()
            print("maximum shape",len(seq),len(seq[0]),left,flush=True)
            del temp
        f=out/(k+".jsonl")
        with f.open("x",encoding="utf8") as w:
            for i,x in enumerate(data):
                parts=[fixed.score(y,net,tr,dev,i==0) for y in split(x)]
                w.write(json.dumps(dict(id=x["id"],parts=parts),allow_nan=False)+"\n")
                w.flush()
                if i%10==0:print(k,i,len(data),round(time.time()-start,1),flush=True)
        fixed.check(net,src)
        stamps.append(dict(key=k,n=len(data),sha=fixed.sha(f),adapter=v["sha"]))
    assert torch.are_deterministic_algorithms_enabled()
    meta=dict(arms=stamps,seed=42,steps=0,api=0,base=cfg["revision"],parent=cfg["parent"],bind=fixed.sha("bind.json"),
              seconds=time.time()-start,peak=torch.cuda.max_memory_allocated(),torch=torch.__version__,
              unchanged=True,device=torch.cuda.get_device_name(),files=len(base["verified"]))
    (out/"done.json").write_text(json.dumps(meta,allow_nan=False),"utf8")
    print(meta,flush=True)

if __name__=="__main__":
    main()
