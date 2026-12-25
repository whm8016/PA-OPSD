"""Recover missing answers only, then evaluate the saved adapter without updates."""
import sys,time,shutil
from .first import setup
from .series import retry_transport
from .snapshot import PIN
from ..sft_foundation23.common import *
from ..sft_foundation23 import rounds,measure

def infer(root,port,name,items,p):
    d=root/(name+"_input")
    d.mkdir()
    save(d/"dev.jsonl",items)
    entry=Path(__file__).with_name("resume_gpu.py")
    original=read(root/"e4_formal/config.json")["files"]
    assert original["train.py"]==sha(rounds.trainer("V4")) and original["evaluate.py"]==sha(SRC/"evaluate.py")
    cfg=measure.config("V4",p/"adapter")
    assert cfg["pin"]==PIN
    cfg.update(operation="read_only",entry=sha(entry),trainer=original["train.py"],inputs=sha(d/"dev.jsonl"),
               n=len(items),fingerprint=read(p/"training.json")["final"])
    dump(d/"config.json",cfg)
    files={"dev.jsonl":d/"dev.jsonl","config.json":d/"config.json","resume_gpu.py":entry,
           "evaluate.py":SRC/"evaluate.py","train.py":rounds.trainer("V4")}
    cmd=ENV+f"{gpu.PY} -B -u resume_gpu.py {gpu.BASE} {gpu.OLD} {remote(root/'e4_formal/result/adapter')}"
    dest=gpu.launch(port,name,files,cmd)
    rec=read(dest/"receipt.json")
    assert rec["updates"]==0 and rec["frozen"] and rec["pin"]==PIN and rec["fingerprint"]==cfg["fingerprint"]
    generated=rows(dest/"responses.jsonl")
    assert len(generated)==rec["n"]==len(items)
    for r,x in zip(generated,items,strict=True):
        assert all(r[k]==x[k] for k in ("id","prediction","prompt"))
        assert r["content"]==engine().decode(r["tokens"],skip_special_tokens=True)
        assert r["stopped"]==(r["tokens"][-1] in EOS) and (r["stopped"] or len(r["tokens"])==384)
    dump(dest.parent/"verified.json",dict(**rec,outputs=sha(dest/"responses.jsonl")))
    return generated

def main(out,port,access,snap):
    root=out.parent
    setup(root,port,access)
    gpu.transit=retry_transport(gpu.transit)
    while not (root/snap/"exit.txt").exists():time.sleep(4)
    assert (root/snap/"exit.txt").read_text().strip()=="0"
    p=root/snap/"result"
    data=read(p.parent/"verified.json")
    assert data["adapter"]==PIN and all(sha(p/k)==h for k,h in data["files"].items())
    prior=rows(p/"responses.jsonl")
    dev=rows(root/"pack02/V4/dev.jsonl")
    assert 93==len(prior)==data["n"] and len(dev)==140
    assert sha(root/"pack02/V4/dev.jsonl")==read(root/"e4_formal/config.json")["files"]["dev.jsonl"]
    selected=[0,30,61,92]
    dump(out/"config.json",dict(port=port,snapshot=snap,original=data,probe=selected,n_missing=47,entry=sha(Path(__file__))))
    smoke=infer(root,port,out.name+"_probe",[dev[i] for i in selected],p)
    assert smoke==[prior[i] for i in selected],"Replayed answers differ from the saved prefix"
    dump(out/"probe.json",dict(exact=4,updates=0,api=0))
    print("4 exact, continuing from 94",flush=True)
    tail=infer(root,port,out.name+"_tail",dev[len(prior):],p)
    save(out/"combined.jsonl",prior+tail)
    dump(out/"generation.json",dict(updates=0,adapter=PIN,prior=len(prior),new=len(tail),outputs=sha(out/"combined.jsonl")))
    measure.dataset=lambda variant:root/"pack02/V4"
    measure.remote=lambda path:remote(root/"e4_formal/result/adapter")
    check=root/"e4_val"
    check.mkdir()
    val=measure.measure(check,port,"V4",p/"adapter",False)
    assert val["adapter"]==PIN and val["frozen"]
    dump(out/"verified.json",dict(complete=[1,2,3,4],generation=read(out/"generation.json"),val=val))
if __name__=="__main__":main(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
