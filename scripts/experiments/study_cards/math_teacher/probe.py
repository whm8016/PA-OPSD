"""Check the frozen teacher on prefixes sampled by the unassisted policy."""
from .ship import pin,launch,collect,PY,MODEL,ADAPTER
from .support import start,bind,keyed
from . import ROOT,choices
from ...tutor_repair.task import read,write,digest,rows,add

def run(out,mode,proof=None):
    assert mode in ("pilot","rest")
    choices.validate()
    panel="quote_panel02"
    target,meta=start(out,panel,"access01",("gpu_shared.py","probe_worker.py","choices.py"))
    paired=keyed(panel)
    idx={x["i"]:x for x in rows(pin(panel,"rows.jsonl"))}
    ids=[x["i"] for x in rows(pin(panel,mode+".jsonl")) if x["order"]=="forward" and x["arm"]=="raw"]
    assert len(ids)==len(set(ids))==(4 if mode=="pilot" else 54)
    spec={**meta,"cap":192,"batch":4,"plan":digest(ROOT/"同前缀方案.md"),
          "locked":digest(ROOT/"执行锁定.md"),"workers":{n.name:digest(n) for n in target.iterdir()},
          "arms":["raw","focus","quote","guided","donor"]}
    if mode=="rest":
        receipt=read(pin(proof,"verified.json"))
        assert receipt["stage"]=="pilot" and receipt["protocol"]==spec
        assert set(receipt["ids"]).isdisjoint(ids) and set(receipt["ids"]+ids)==set(idx)
    for i in ids:
        r=idx[i]
        assert set(paired[i])==set(spec["arms"]) and set(choices.candidates(r))=={"history","current"}
        add(out/"samples.jsonl",dict(i=i,q=r["q"],anchor=r["anchor"],changed=r["changed"]))
        add(target/"tasks.jsonl",dict(i=i,q=r["q"],anchor=r["anchor"],messages=paired[i]))
    write(out/"protocol.json",spec)
    bind(out,dict(spec,stage=mode,ids=ids))
    dest=launch(out,target,f"{PY} -u probe_worker.py {MODEL} {ADAPTER}",2400)
    collect(out,dest,2400)
