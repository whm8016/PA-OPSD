"""Check real package gradients with the paired trainer's CE reduction on CPU."""
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import runpy
import sys

import torch
from . import BASE, DK, MODEL, ROOT, REF, dump, encode, engine, lines, prompt, read, rows, sha
from .pack import ARMS


def check(audit,pack,out):
    torch.set_num_threads(1)
    out.mkdir(exist_ok=False)
    trainer=Path("scripts/experiments/paper21/train_ce.py")
    with patch.dict(sys.modules,{"original":SimpleNamespace()}):
        masked=runpy.run_path(str(trainer))["masked"]
    sv=read(pack/"verified.json")
    assert sv["audit"]==sha(audit/"verified.json")
    info=rows(pack/"index.jsonl")
    data=rows(audit/"read.jsonl")
    base=rows(DK/"demo01/result/rollouts.jsonl")
    fit=rows(DK/"fit.jsonl")
    draft=rows(DK/"draft.jsonl")
    results={}
    all_rows={}
    for arm in ARMS:
        p=pack/(arm+".jsonl")
        assert sha(p)==sv["arms"][arm]["sha"]
        all_rows[arm]=rows(p)
        seen=[]
        for j,(z,d,mark,x,f,b) in enumerate(zip(all_rows[arm],data,info,draft,fit,base,strict=True)):
            assert z["id"]==d["id"]==mark["id"]==x["id"]==f["id"]==b["id"]
            assert j==d["i"]==mark["i"] and z["public"]==f["public"]
            assert prompt(z["public"])==x["prompt"] and z["teacher"]==f["teacher"]
            g,k=z["gold"],z["keep"]
            assert len(g)==len(k) and g[-1]==151645 and engine().decode(g)==z["content"]
            assert set(k)<={0,1} and sum(k)>0
            active=arm!="fallback" and (mark["decision"]=="C" or (mark["decision"]=="O" and arm=="oec"))
            if active:
                cut=d["cut"]
                assert g[:cut]==x["tokens"][:cut] and k.index(1)==cut
                expected=encode(d["v"]["first"])
                if arm!="first":
                    expected=expected+encode(d["v"]["rest"])+[151645]
                assert [w for w,v in zip(g,k) if v]==expected
                assert not REF.search(engine().decode(expected))
                assert not set(REF.findall(engine().decode(g[:cut])))-set(d["old"])
            else:
                assert g==b["tokens"] and all(k)
            # Synthetic scores. Only label identity, count and direct logit derivatives are checked.
            y=torch.tensor(g)%17
            keep=torch.tensor(k)
            logits=torch.zeros((len(y),17),requires_grad=True)
            loss=masked(logits,y,keep)/4
            loss.backward()
            expected_grad=(1/17-torch.nn.functional.one_hot(y,17).float())*keep[:,None]/(keep.sum()*4)
            err=(logits.grad-expected_grad).abs().max().item()
            assert err<1e-7 and (logits.grad.abs().sum(-1)>0).tolist()==list(map(bool,k))
            seen.append(dict(i=j,id=z["id"],active=active,cut=k.index(1),
                             tokens=len(g),kept=sum(k),max_abs_cpu_gradient_error=err))
        assert len(seen)==128
        lines(out/(arm+".jsonl"),seen)
        results[arm]=dict(expert=sum(r["active"] for r in seen),
                          retained_non_greeting=sum(r["cut"]>3 for r in seen),
                          kept=sum(r["kept"] for r in seen),
                          masked=sum(r["tokens"]-r["kept"] for r in seen),
                          error=max(r["max_abs_cpu_gradient_error"] for r in seen))
    for a,b in zip(all_rows["first"],all_rows["full"],strict=True):
        assert a["gold"]==b["gold"]
        assert all(a[k]==b[k] for k in a if k!="keep")
    tests=ROOT/"tests02/pytest.log"
    assert "17 passed" in tests.read_text("utf8")
    rec=dict(base=BASE,model=MODEL,pack_sha=sha(pack/"verified.json"),trainer=sha(trainer),
             this_source=sha(__file__),test_source=sha("tests/test_expert21.py"),tests=sha(tests),
             imports={x.name:sha(x) for x in Path(__file__).parent.glob("*.py")},
             cpu_synthetic=True,gpu=False,api=0,checks=results)
    dump(out/"verified.json",rec)
    print(rec["checks"])
