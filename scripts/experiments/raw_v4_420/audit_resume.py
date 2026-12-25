"""Validate the recovered training trace and join two independently hashed readouts."""
import sys,shutil,math,time
from statistics import mean
from .snapshot import PIN
from ..sft_foundation23.common import *
from ..sft_foundation23.rounds import changes

def run(out,source,run):
    root=out.parent
    snap=root/source
    recov=root/run
    p=snap/"result"
    old=root/"e4_formal"
    s=root/"e4_formal_input"
    assert (root/"series01/exit.txt").read_text().strip()=="1"
    m=read(snap/"verified.json")
    assert sha(snap/"saved.tgz")==m["archive"]
    assert all(sha(p/k)==v for k,v in m["files"].items())
    cfg=read(s/"config.json")
    assert all(sha(s/k)==v for k,v in cfg["files"].items())
    assert sha(s/"config.json")==read(old/"config.json")["files"]["config.json"]
    a=root/"e3_formal/result/adapter"
    tr=read(p/"training.json")
    assert tr["pin"]==sha(a/"adapter_model.safetensors")==cfg["pin"]
    assert tr["reload"] and tr["first"]==cfg["first"] and tr["init"]==cfg["fingerprint"]!=tr["final"]
    assert sha(p/"adapter/adapter_model.safetensors")==tr["saved"]==PIN
    data=rows(s/"train.jsonl")
    trace=rows(p/"rollouts.jsonl")
    steps=rows(p/"steps.jsonl")
    shifts=rows(p/"shift.jsonl")
    assert len(shifts)==4 and all(z["correct_tv"]<.05 and z["off_by_one_tv"]>z["correct_tv"]+.2 for z in shifts)
    assert len(data)==len(trace)==420 and len(steps)==tr["updates"]==105
    for j,(x,z) in enumerate(zip(data,trace,strict=True)):
        assert x["id"]==z["id"] and x["prompt"]==z["prompt"] and x["target"]==z["tokens"]
        assert z["offset"]==len(x["prompt"])-1 and z["tokens"][-1]==z["eos"]==151645
        assert len(z["grad"])==len(z["tokens"])==len(z["position_ce"]) and z["grad"][-1]>0 and z["direct_error"]<.012
        assert abs(mean(z["position_ce"])-z["loss"])<2e-5 and z["step"]==j//4+1
    for j,z in enumerate(steps):
        q=trace[4*j:4*j+4]
        assert z["step"]==j+1 and z["lr"]==5e-5 and z["grad"]>0 and z["ids"]==[t["id"] for t in q]
        assert abs(z["loss"]-mean(t["loss"] for t in q))<1e-6 and z["base_unchanged"]
        assert z["lora_delta"]>0 and z["logits_delta"]>0
        assert z["tokens"]==sum(len(t["tokens"]) for t in q)
    diff=changes(p/"adapter",a)
    dump(out/"effective_updates.json",diff)
    summary=dict(adapter=PIN,parent=tr["pin"],updates=len(steps),fit=len(data),tokens=sum(z["tokens"] for z in steps),
        grad_min=min(z["grad"] for z in steps),nonzero=sum(v>0 for z in trace for v in z["grad"]),
        error=max(z["direct_error"] for z in trace),layers=len(diff),delta=math.sqrt(sum(t*t for t in diff.values())),
        ce=mean(z["loss"] for z in steps),snapshot=source,recovery=run,entry=sha(Path(__file__)))
    assert summary["tokens"]==71794
    dump(out/"training.json",summary)
    print(summary,flush=True)
    while not (recov/"generation.json").exists():
        assert not (recov/"exit.txt").exists()
        time.sleep(5)
    final=rows(recov/"combined.jsonl")
    assert sha(recov/"combined.jsonl")==read(recov/"generation.json")["outputs"]
    for stage in ("probe","tail"):
        folder=root/(run+"_"+stage)
        stats=read(folder/"verified.json")
        assert stats["outputs"]==sha(folder/"result/responses.jsonl")
        assert stats["updates"]==0 and stats["pin"]==PIN and stats["fingerprint"]==tr["final"]
    assert final==rows(p/"responses.jsonl")+rows(root/(run+"_tail/result/responses.jsonl"))
    assert [final[i] for i in [0,30,61,92]]==rows(root/(run+"_probe/result/responses.jsonl"))
    assert len({x["id"] for x in final})==len(final)==140
    for x,y in zip(rows(s/"dev.jsonl"),final,strict=True):
        assert all(x[k]==y[k] for k in ["id","prediction","prompt"])
        assert engine().decode(y["tokens"],skip_special_tokens=True)==y["content"]
        assert 0<len(y["tokens"])<=384 and not set(y["tokens"][:-1])&EOS
        assert y["stopped"]==(y["tokens"][-1] in EOS) and (y["stopped"] or len(y["tokens"])==384)
    # Preserve interrupted job's log, archive, and partial responses. Only publish verified combined readout.
    dest=old/"result"
    assert not dest.exists()
    dest.mkdir()
    shutil.copytree(p/"adapter",dest/"adapter")
    for name in ["training.json","rollouts.jsonl","steps.jsonl","shift.jsonl"]:
        shutil.copyfile(p/name,dest/name)
    shutil.copyfile(recov/"combined.jsonl",dest/"responses.jsonl")
    assert sha(dest/"adapter/adapter_model.safetensors")==PIN
    summary.update(dev=140,outputs=sha(dest/"responses.jsonl"),empty=sum(not x["content"].strip() for x in final),
                   truncated=sum(not x["stopped"] for x in final),prior=93,additional=47,probe=4)
    dump(out/"verified.json",summary)
    dump(old/"verified.json",summary)
    print(summary,flush=True)
if __name__=="__main__":run(Path(sys.argv[1]),*sys.argv[2:])
