"""Make byte-for-byte copies of the existing audited function definitions for an offline job."""
import ast
import hashlib
from pathlib import Path
import shutil
from . import ROOT,PRIOR,DIR
from .ship import pin
from ...tutor_repair.task import digest,read,write,rows
SOURCES={"bridge_opd.py":["sample","loss_fn"],"content_opsd.py":["logits"],"plan_a/warm.py":["reference","change"]}

def functional_source():
    src="""from contextlib import nullcontext
from types import SimpleNamespace
import math
import torch

def check(x,msg):
    if not x:
        raise AssertionError(msg)

"""
    funcs={}
    for f,which in SOURCES.items():
        code=(DIR.parent/f).read_text("utf8")
        funcs[f]={"file":digest(DIR.parent/f)}
        asts={n.name:n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef)}
        for name in which:
            node=asts[name]
            start=min([node.lineno]+[d.lineno for d in node.decorator_list])
            text="\n".join(code.splitlines()[start-1:node.end_lineno])
            src+=text+"\n\n"
            funcs[f][name]=hashlib.sha256(text.encode()).hexdigest()
    src+="op=SimpleNamespace(logits=logits)\n"
    compile(src,"lib.py","exec")
    return src,funcs

def start(out,panel,access,files):
    pre=read(pin(access,"ready.json"))
    data=read(pin(panel,"manifest.json"))
    assert data["quote"]==digest(ROOT/"旧题摘录预案.md")
    assert pre["base"]==data["base"]["verified"]
    assert data["parent"]==pre["parent"]["adapter_model.safetensors"]
    sha=read(PRIOR/"autodl01/pilot01/freeze.json")["sha"]
    target=out/"payload"
    target.mkdir()
    for f in files:
        assert digest(out/"code"/f)==digest(DIR/f)
        shutil.copyfile(out/"code"/f,target/f)
    shutil.copyfile(pin(access,"base.sha"),target/"base.sha")
    shutil.copyfile(PRIOR/"autodl01/gpu.py",target/"gpu.py")
    assert digest(target/"gpu.py")==read(PRIOR/"autodl01/inputs.json")["worker"]
    src,funcs=functional_source()
    (target/"lib.py").write_text(src,encoding="utf8",newline="\n")
    write(target/"pin.json",data["base"])
    write(out/"origin.json",dict(helpers=funcs,lib=digest(target/"lib.py")))
    return target,dict(panel=digest(pin(panel,"manifest.json")),snapshot=sha,parent=pre["parent"],
                       quote=data["quote"],base=data["base"]["verified"],api=0,seed=1218)


def bind(out,parameters):
    root=out/"payload"
    write(root/"bind.json",dict(parameters,files={p.name:digest(p) for p in root.iterdir()}))
    return digest(root/"bind.json")


def validate(name):
    receipt=read(pin(name,"returned.json"))
    folder=ROOT/name
    p,r=folder/"payload",folder/"result"
    assert receipt["exit"]==0 and receipt["archive"]==digest(pin(name,"return.tar"))
    assert all(digest(folder/k)==d for k,d in receipt["files"].items())
    spec=read(p/"bind.json")
    assert all(digest(p/k)==v for k,v in spec["files"].items())
    cfg,done=(read(r/f) for f in ("config.json","done.json"))
    assert read(r/"status.json")["status"]=="done" and cfg["sha"]==digest(p/"bind.json")
    assert spec["api"]==cfg["api"]==done["api"]==0 and cfg["seed"]==spec["seed"]
    assert done["fixed"]==spec["snapshot"] and cfg["parent"]==spec["parent"]
    return p,r,spec,cfg,done


def keyed(panel,order="forward"):
    group={}
    for part in ("pilot","rest"):
        for x in rows(pin(panel,part+".jsonl")):
            if x["order"]==order:
                assert x["arm"] not in group.setdefault(x["i"],{})
                group[x["i"]][x["arm"]]=x
    assert len(group)==58 and all(len(t)==5 for t in group.values())
    return group
