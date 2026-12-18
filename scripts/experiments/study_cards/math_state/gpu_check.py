"""Local, deterministic checks on returned generations, independent of semantic judgements."""
import json,hashlib,sys,shutil
from pathlib import Path
from collections import Counter
from tokenizers import Tokenizer
from . import BASE
from .bundle import sha
from ...tutor_repair.task import read,rows,write,split,facts,status

def validate(root,label):
    folder=root/label
    meta=read(root/"inputs.json")
    tok=Tokenizer.from_file("data/models/qwen2.5-7b-instruct-a09a354/tokenizer.json")
    plan=BASE/meta["panel"]
    assert meta["plan"]==sha(BASE/"第一问约定.md")
    ctx=read(folder/"config.json")
    done=read(folder/"done.json")
    assert read(folder/"status.json")["status"]=="done"
    assert ctx["worker"]==meta["worker"]==sha(root/"gpu.py")
    assert ctx["parent"]==meta["files"]["adapter_model.safetensors"]
    sums={k:v for v,k in (x.split() for x in (root/"base.sha").read_text().splitlines())}
    assert sums==ctx["base"]["verified"]==read(root/"pin.json")["verified"]
    assert ctx["input"]==done["input"]==sha(root/"inputs.json")
    assert done["response_sha"]==sha(folder/"responses.jsonl")
    frozen=read(folder/"freeze.json")
    assert done["lora_before"]==done["lora_after"]==frozen["sha"] and done["unchanged"]
    assert frozen["modules"]==196 and frozen["lora_tensors"]==392
    assert ctx["steps"]==done["steps"]==done["gradients"]==ctx["api"]==done["api"]==frozen["trainable"]==0
    assert ctx["bf16"] and not ctx["do_sample"] and ctx["max_new_tokens"]==192
    key=ctx["stage"]+".jsonl"
    assert sha(root/key)==meta["files"][key] and sha(plan/key)==read(plan/"binding.json")["files"][key]
    rec=rows(folder/"responses.jsonl")
    assert len(rec)==ctx["n"]==done["n"]==(16 if ctx["stage"]=="pilot" else 168)
    per=[]
    for x,t,z in zip(rec,rows(plan/key),rows(root/key),strict=True):
        assert all(x[k]==t[k]==z[k] for k in ["i","prediction","order","arm","prompt"])
        assert z["public"]==t["public"]
        assert x["pad"]>=0 and 0<=len(x["tokens"])<=192
        assert x["content"]==tok.decode(x["tokens"],skip_special_tokens=True)
        assert x["ended"]==bool(x["tokens"] and x["tokens"][-1] in frozen["stop"])
        assert not set(x["tokens"][:-1])&set(frozen["stop"])
        assert x["ended"] or len(x["tokens"])==192
        q=facts(t)[0]
        per.append(dict(i=x["i"],q=q,order=x["order"],arm=x["arm"],prediction=x["prediction"],
                       tokens=len(x["tokens"]),empty=not bool(x["content"].strip()),ended=x["ended"],
                       **status(t,x["content"])))
    return per,dict(n=len(rec),ended=sum(r["ended"] for r in rec),empty=sum(r["empty"] for r in per),steps=0,api=0,
        frozen=frozen,model=ctx["parent"],source=done["response_sha"],peak_gib=done["max_allocated"]/2**30)

def run(run,label,save):
    root=BASE/run
    out=root/save
    out.mkdir()
    try:
        z,info=validate(root,label)
        write(out/"samples.json",z)
        write(out/"audit.json",dict(label=label,**info,code=sha(Path(__file__))))
        print(label,info)
        write(out/"status.json",dict(status="done",n=len(z)))
    except BaseException:
        import traceback
        write(out/"status.json",dict(status="failed",trace=traceback.format_exc()))
        raise

if __name__=="__main__":run(*sys.argv[1:])
