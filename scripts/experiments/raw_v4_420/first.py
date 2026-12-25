"""Run the original clean baseline's first epoch trainer with the 384-token readout."""
from ..sft_foundation23.common import *
from .access import transit
import sys,ctypes

def setup(root,port,access):
    assert not ctypes.windll.kernel32.GetConsoleWindow()
    info=read(root/access/"status.json")[str(port)]
    assert info["connected"] and info["scp"]
    gpu.device=lambda p:info["device"] if p==port else None
    gpu.transit=lambda p:transit(p,info["source"])
    gpu.ROOT=root
    gpu.FOLDER="opsd-bupt/runs/"+root.name

def verify(p,d,smoke):
    tar=p.parent
    assert sha(tar/"return.tgz")==read(tar/"transfer.json")["sha"]
    train=rows(d/"tokens.jsonl")
    config=read(p/"config.json")
    orig=read(V4/"config.json")
    assert all(config[k]==orig[k] for k in ["base","seed","lr","batch","init_seed","code","arm"])
    assert config["pin"]==sha(d/"manifest.json") and config["entry"]==sha(d/"runner.py")
    n,m=(4,4) if smoke else (420,140)
    roll=rows(p/"rollouts.jsonl")
    st=rows(p/"steps.jsonl")
    dv=rows(p/"generate/responses.jsonl")
    rec=read(p/"receipt.json")
    gen=read(p/"generate/config.json")
    assert gen["max_new_tokens"]==384 and gen["batch_size"]==1 and gen["greedy"]
    assert rec["reload"] and rec["updates"]==len(st)==n//4 and len(roll)==n and len(dv)==rec["responses"]==m
    assert len(roll)==len(config["ids"]) and len(dv)==len(config["dev"])
    for x,y,k in zip(roll,train[:n],config["ids"],strict=True):
        assert x["id"]==y["id"]==k and x["prompt"]==y["prompt"] and x["tokens"]==y["target"] and x["tokens"][-1]==151645
    for i,s in enumerate(st):
        assert s["updated"] and s["grad"]>0 and s["logit_delta"]>0 and s["base_equal"]
        assert len(s["direct_grad"])==len(roll[4*i]["tokens"]) and min(s["direct_grad"])>0
        assert s["tokens"]==sum(len(x["tokens"]) for x in roll[4*i:4*i+4])
    assert st[0]["lora_delta"]>0
    labels=gold()
    for x,y,z in zip(dv,train[420:420+m],rows(d/"dev.jsonl")[:m],strict=True):
        assert x["id"]==y["id"]==z["id"] and x["prompt"]==y["prompt"] and x["prediction"]==z["prediction"]
        assert x["content"]==engine().decode(x["tokens"],skip_special_tokens=True)
        assert 0<len(x["tokens"])<=384 and not set(x["tokens"][:-1])&EOS and (len(x["tokens"])==384 or x["tokens"][-1] in EOS)
    if smoke: assert rec["empty"]==0
    ad=sha(p/"adapter/adapter_model.safetensors")
    assert gen["adapter_sha256"]==ad
    report=dict(adapter=ad,updates=len(st),fit=n,dev=m,tokens=sum(s["tokens"] for s in st),
        grad_min=min(s["grad"] for s in st),min_direct=min(min(s["direct_grad"]) for s in st),
        delta=st[0]["lora_delta"],outputs=sha(p/"generate/responses.jsonl"),empty=rec["empty"],
        truncated=sum(x["tokens"][-1] not in EOS for x in dv),diagnosis_correct=sum(x["prediction"]==labels[x["id"]]["diagnosis"] for x in dv),calls=0)
    dump(tar/"verified.json",report)
    print(report,flush=True)
    return report

def main(out,port,access,tag):
    root=out.parent
    setup(root,port,access)
    d=root/"pack02/init"
    report=read(d.parent/"verified.json")
    assert report["prompts_equal"]==560 and report["tokens"]==71794
    assert all(sha(d/f)==h for f,h in report["init"].items())
    files={f:d/f for f in ["runner.py","manifest.json","sft420.jsonl","dev.jsonl"]}
    for mode in ("smoke","formal"):
        name=tag+"_"+mode
        cmd=f"{gpu.PY} -B -u runner.py --model {gpu.BASE} --pin {gpu.OLD}/pin --inputs . --arm sft420 --mode {mode} --seed 42 --out result"
        if mode=="formal":
            assert stats["updates"]==1 and not stats["empty"]
            cmd+=f" --previous ../{tag}_smoke/result"
        print(name,flush=True)
        p=gpu.launch(port,name,files,cmd)
        stats=verify(p,d,mode=="smoke")
        if mode=="formal":
            assert all(abs(x["loss"]-y["loss"])<1e-5 for x,y in zip(rows(root/(tag+"_smoke/result/rollouts.jsonl")),rows(p/"rollouts.jsonl")[:4],strict=True))
            assert stats["tokens"]==71794
        dump(out/(mode+".json"),stats)
    dump(out/"verified.json",stats)

if __name__=="__main__": main(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
