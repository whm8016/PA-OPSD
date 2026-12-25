"""Read back the local AdamW files. This tool never restores or writes a model."""
import hashlib
import math
import re
import sys

from . import R, START, dump, read, sha
from .verify import JOINT


def prefix(path, n):
    with path.open("rb") as src:
        h=hashlib.sha256()
        for _ in range(n):
            line=src.readline()
            assert line.endswith(b"\n")
            h.update(line)
    return h.hexdigest()


def compare_restart(job):
    """Compare completed common work only. The interrupted trial has no final model."""
    assert re.fullmatch(r"deskequal_fit6[2-9]",job.name)
    earlier=R/"deskequal_fit61"
    assert read(earlier/"exit.json")["exit"]!=0 and not (earlier/"verified.json").exists()
    assert read(earlier/"interruption.json")["updates"]==2
    assert sha(earlier/"payload/bind.json")==sha(job/"payload/bind.json")
    before=read(earlier/"bind.json")
    after=read(job/"bind.json")
    for name in ("uuid","teacher","start","base_files","versions","seed","opening_multiplier","policy","sha"):
        assert before[name]==after[name],name
    logs={}
    for file,n in [("rollouts.jsonl",8),("steps.jsonl",2)]:
        old=earlier/"result"/file
        assert sha(old)==prefix(old,n)==prefix(job/"result"/file,n)
        logs[file]=sha(old)
    first=sha(earlier/"result/step1.json")
    assert first==sha(job/"result/step1.json")
    return dict(matched_steps=2,samples=8,first=first,logs=logs,trial=sha(earlier/"interruption.json"),
                interrupted=sha(earlier/"bind.json"),replacement=sha(job/"bind.json"))


def state_check(old, state, n, final=None):
    import torch
    names=[k for k in state if k.endswith(".weight")]
    keys={n.replace(".default.",".") for n in names}
    assert len(names)==len(old) and keys==old.keys()
    assert set(state)=={name+s for name in names for s in ("",".exp_avg",".exp_avg_sq",".step")}
    if final is not None:
        assert final.keys()==keys
    changed=0
    distance=[]
    current={}
    for name in names:
        key=name.replace(".default.",".")
        assert ".default." in name and ".lora_" in name and state[name+".step"].item()==n
        param,mean,square=[state[name+k] for k in ("",".exp_avg",".exp_avg_sq")]
        assert param.shape==mean.shape==square.shape==old[key].shape
        assert param.dtype==mean.dtype==square.dtype==old[key].dtype==torch.float32
        assert torch.isfinite(param).all() and torch.isfinite(mean).all() and torch.isfinite(square).all()
        assert square.min()>=0 and square.max()>0
        delta=(param.double()-old[key].double()).norm().item()
        assert 0<delta<math.inf
        distance.append(delta)
        changed+=1
        if final is not None:
            assert torch.equal(final[key],param)
        current[key]=param
    return current, dict(changed=changed, norm=math.hypot(*distance), final_matched=final is not None)


def inspect(job):
    from safetensors.torch import load_file
    from .replay import check
    from .desk import verify_local
    v=read(job/"verified.json")
    cfg=verify_local(job)
    assert cfg["train"] and cfg["start"]==v["start"]==START and v["n"]==128 and v["steps"]==32
    replay=check(job)
    before=JOINT/"uniform/adapter/adapter_model.safetensors"
    final=job/"result/adapter/adapter_model.safetensors"
    assert sha(before)==START and sha(final)==v["student"]
    old=load_file(str(before))
    assert len(old)==392 and {x.name for x in (job/"recovery").iterdir()}=={"8","16","24","32"}
    details=[]
    for n in (8,16,24,32):
        d=job/"recovery"/str(n)
        src=read(d/"status.json")
        full=d/"student_optimizer.safetensors"
        assert src["steps"]==n and src["bind"]==sha(job/"bind.json")
        assert src["student_optimizer"]==sha(full)
        assert src["rollouts"]==prefix(job/"result/rollouts.jsonl",4*n)
        assert src["batches"]==prefix(job/"result/steps.jsonl",n)
        old,checks=state_check(old,load_file(str(full)),n,load_file(str(final)) if n==32 else None)
        assert checks["changed"]==392
        details.append(dict(n=n,source=sha(d/"status.json"),**checks))
    match=compare_restart(job) if v["key"]=="equal" and job.name.endswith("62") else None
    return dict(adapter=v["student"],steps=details,run=sha(job/"verified.json"),decode=replay,
                restart=match,api=0)


def main(tag,*names):
    import torch
    torch.set_num_threads(1)
    assert re.fullmatch("states[0-9]+",tag) and names and len(names)==len(set(names))
    target=R/tag
    target.mkdir()
    status={}
    for name in names:
        assert re.fullmatch("desk(control|equal|feedback|local)_fit[5-9][0-9]",name)
        status[name]=inspect(R/name)
        dump(target/(name+".json"),status[name])
        print(name,[row["norm"] for row in status[name]["steps"]],flush=True)
    dump(target/"verified.json",dict(groups=status,api=0,entry=sha(__file__)))


if __name__=="__main__":
    main(*sys.argv[1:])
