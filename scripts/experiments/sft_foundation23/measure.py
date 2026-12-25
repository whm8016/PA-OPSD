"""Launch no-update loss checks with all public prompts. Never write labels to the trainer."""
import sys,math
from statistics import mean
from .common import *

def config(variant,adapter):
    return dict(base=BASE,variant=variant,pin=sha(adapter/"adapter_model.safetensors"),
                peft=sha(adapter/"adapter_config.json"),evaluate=sha(SRC/"evaluate.py"))

def measure(out,port,variant,adapter,short):
    files=dataset(variant)
    report=read(files.parent/"verified.json")[variant]
    assert sha(files/"check.jsonl")==report["hashes"]["check.jsonl"]
    batch=rows(files/"check.jsonl")
    if short:
        batch=batch[:4]+batch[-4:]
    n_train=sum(x["split"]=="train" for x in batch)
    n_dev=len(batch)-n_train
    assert (n_train,n_dev)==((4,4) if short else (report["n_train"],140))
    save(out/"check.jsonl",batch)
    cfg=config(variant,adapter)
    cfg.update(operation="eval",input=sha(out/"check.jsonl"),n_train=n_train,n_dev=n_dev)
    dump(out/"config.json",cfg)
    paths={"config.json":out/"config.json","check.jsonl":out/"check.jsonl","evaluate.py":SRC/"evaluate.py"}
    cmd=(ENV if variant=="A" else "")+f"{gpu.PY} -B -u evaluate.py {gpu.BASE} {gpu.OLD} {remote(adapter)}"
    p=gpu.launch(port,out.name+"_gpu",paths,cmd)
    info=read(p/"receipt.json")
    assert info["updates"]==0 and info["frozen"] and info["pin"]==cfg["pin"]
    result=rows(p/"loss.jsonl")
    for x,y in zip(batch,result,strict=True):
        assert x["id"]==y["id"] and x["split"]==y["split"] and len(x["target"])==len(y["position_ce"])==y["tokens"]
        assert y["position_ce"][-1]==y["eos_ce"] and abs(mean(y["position_ce"])-y["loss"])<2e-5 and math.isfinite(y["loss"])
    summary=dict(adapter=info["pin"],frozen=True,receipt=info,source=sha(p/"loss.jsonl"))
    for l in ["train","dev"]:
        tr=[x for x in result if x["split"]==l]
        summary[l]=dict(n=len(tr),loss=mean(x["loss"] for x in tr),eos=mean(x["eos_ce"] for x in tr),
                         eos_top1=sum(x["top_eos"] in EOS for x in tr),tokens=sum(x["tokens"] for x in tr),
                         acc=sum(x["match"] for x in tr)/sum(x["tokens"] for x in tr))
    dump(out/"verified.json",summary)
    print(summary,flush=True)
    return summary

def initial(out,variant,port):
    bind(port)
    origin=V4 if variant in ("V4","M") else A
    assert sha(origin/"adapter/adapter_model.safetensors")==read(dataset(variant).parent/"verified.json")[variant]["pin"]
    for phase in ["probe","full"]:
        tag=R/(out.name+"_"+phase)
        tag.mkdir()
        met=measure(tag,port,variant,origin/"adapter",phase=="probe")
    dump(out/"verified.json",met)
if __name__=="__main__":
    initial(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
