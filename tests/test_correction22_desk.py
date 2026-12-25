"""The laptop has a private backend. No test may start a model or a network connection."""
import ast
import copy
import pytest
from scripts.experiments.correction22 import desk,desk_check,R,SRC,read,rows,sha,BASE
from scripts.experiments.correction22.panel import get_plan


@pytest.mark.parametrize("tag",["experience_fit03","revisit_smoke02","mix_fit52","ce_smoke51",
                                "train_fit60","probe_fit50/..","probe_fit51x","experience_train51"])
def test_no_overlap(tag):
    with pytest.raises(AssertionError):
        desk.label(tag)

@pytest.mark.parametrize("key",list(desk.ROUTES))
def test_route(key):
    assert desk.label(key+"_smoke51")==(key,True,"51")
    assert desk.label(key+"_fit51")==(key,False,"51")

def test_reread():
    r=dict(i=3,first=40,top=123,first_lp=-1.2)
    x=dict(i=3,first=40,top=123,lp=-1.2)
    assert desk_check.prior_gap(r,x)==-1.2
    for k in ("first","i","top","lp"):
        y=copy.copy(x)
        y[k]+=1
        with pytest.raises(AssertionError):
            desk_check.prior_gap(r,y)

def test_anchor_files():
    assert len(desk.versions())==9
    assert sha(desk.PRIOR/"adapter_model.safetensors")==BASE
    assert read(R/"access02/access.json")["uuid"]!=read(R/"localtest02/verified.json")["card"][0]

@pytest.mark.parametrize("short",[True,False])
def test_exp_inputs(short):
    m,h=desk.tasks("experience",short,None)
    device=R/("experience_smoke03" if short else "experience_fit03")
    assert h["origin"]==sha(R/"mining03/verified.json")
    assert set(m)=={"generic","lesson","public"}
    for k,x in m.items():
        assert len(x)==(4 if short else 128)
        assert x==rows(device/"payload"/(k+".jsonl"))
        if not short:assert [v["id"] for v in x]==get_plan()["fit"]

def test_first_live_and_readout():
    m,h=desk.tasks("mathcheck",False,None)
    assert set(h["models"])=={"mix","ce","kl"}
    table=rows(R/"live01/table.jsonl")
    assert sum(z["approved"] for z in table)==16
    assert sum(bool(z["cuts"]) for z in m["inputs"])==22
    for x,y in zip(m["inputs"],table,strict=True):
        assert x["id"]==y["id"] and len(x["path"])>x["first"]
        if y.get("data"):
            for kind,b in y["data"].items():
                assert len(x["cuts"][kind])==b["k"]
                if b["covered"]:assert x["path"][:b["k"]]==x["cuts"][kind]

def test_snapshot_code_and_launcher():
    for s in ("desk","desk_generate","desk_boot","desk_mirror","desk_check"):
        f=SRC/(s+".py")
        a=ast.parse(f.read_text("utf8"))
        attrs={t.attr for t in ast.walk(a) if isinstance(t,ast.Attribute)}
        assert not attrs.intersection({"ssh","scp","backward","zero_grad","step","train","optimizer"})
    files=read(R/"live02/verified.json")["spec"]["code"]
    assert sha(SRC/"live_math_gpu.py")==files["live_math_gpu"]
    assert sha(SRC/"replay_math.py")==files["replay_math"]
    assert sha(SRC/"localmath.py")==read(R/"relations01/verified.json")["script"]

def test_locked_replay_sources(monkeypatch):
    from scripts.experiments.correction22 import replay_math as replay
    assert replay.anchor("live02")==replay.anchor("live01")
    manifest=read(R/"live01/verified.json")
    with pytest.raises(AssertionError):
        replay.check_source("live01",dict(manifest,selected=21))
    for path in ("auditfix01/replay_math.py","auditfix01/live_math_gpu.py",
                 "live02/table.jsonl","live02/inputs.jsonl","live01/verified.json",
                 "live01/inputs.jsonl","live01/table.jsonl"):
        with monkeypatch.context() as ctx:
            ctx.setattr(replay,"sha",lambda p:"changed" if p==R/path else sha(p))
            with pytest.raises(AssertionError):
                replay.anchor("live01")

def test_restore_default_then_freeze():
    # Execute the exact post-loop block in both payloads without touching the GPU.
    from types import SimpleNamespace as NS
    def run(source,extra_grad=None):
        tree=ast.parse(source.read_text("utf8"))
        fn=next(t for t in tree.body if isinstance(t,ast.FunctionDef) and t.name=="evaluate")
        start=next(i for i,t in enumerate(fn.body) if ast.unparse(t)=="net.set_adapter('default')")
        end=next(i for i,t in enumerate(fn.body) if ast.unparse(t).startswith("save_file("))
        block=compile(ast.Module(body=fn.body[start:end],type_ignores=[]),str(source),"exec")
        base=NS(requires_grad=False,grad=None)
        default=NS(requires_grad=False,grad=extra_grad)
        snapshot=NS(requires_grad=False,grad=None)
        params=[base,default,snapshot]
        events=[]
        def select(name):
            assert name=="default"
            default.requires_grad=True
            events.append("activate")
        def audit(net,path,initial):
            assert initial and path=="parent"
            assert [p.requires_grad for p in net.parameters()]==[False,True,False],"adapter flags"
            events.append("audit")
        def freeze(value):
            assert value is False
            for p in params:p.requires_grad=value
            events.append("freeze")
        net=NS(set_adapter=select,requires_grad_=freeze,parameters=lambda:iter(params))
        exec(block,dict(net=net,parent="parent",warm=NS(audit=audit)))
        assert not any(p.requires_grad for p in params)
        return events
    with pytest.raises(AssertionError,match="adapter flags"):
        run(R/"auditfix01/live_math_gpu.py")
    assert run(SRC/"live_math_gpu.py")==["activate","audit","freeze"]
    with pytest.raises(AssertionError):
        run(SRC/"live_math_gpu.py",extra_grad=1)
