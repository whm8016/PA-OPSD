"""Quantify whether identical first trajectories yielded identical updates."""
import sys
import numpy as np
from safetensors.numpy import load_file
from . import R,DK,rows,read,dump,sha

def compare(a,b):
    def get(job,kind):
        return rows(job/"result"/(kind+".jsonl"))[:4]
    v1,v2=get(a,"rollouts"),get(b,"rollouts")
    s1,s2=get(a,"steps")[0],get(b,"steps")[0]
    assert [x["id"] for x in v1]==[x["id"] for x in v2]
    out=dict(a=str(a),b=str(b),same_initial_batch=v1==v2,grad=[s1["grad"],s2["grad"]],
             initial_outputs_shift_l2=[s1["logit_delta"],s2["logit_delta"]],
             same_first_step=s1==s2)
    if read(a/"result/done.json")["steps"]!=read(b/"result/done.json")["steps"]:
        return out
    paths=[job/"result/adapter/adapter_model.safetensors" for job in (a,b)]
    x,y=[load_file(str(f)) for f in paths]
    assert len(x)==392 and set(x)==set(y)
    diffs={k:(x[k].astype("float64")-y[k].astype("float64")) for k in x}
    out.update(weights=[sha(f) for f in paths],different_parameters=sum(int(np.count_nonzero(z)) for z in diffs.values()),
              parameter_l2=sum(float(np.sum(z*z)) for z in diffs.values())**.5,
              parameter_max=max(float(np.abs(z).max()) for z in diffs.values()),
              changed_modules=sum(bool(np.any(z!=0.)) for z in diffs.values()),params=sum(v.size for v in x.values()))
    ra,rb=get(a,"responses"),get(b,"responses")
    assert [x["prompt"] for x in ra]==[x["prompt"] for x in rb]
    out["first_differing_idx"]=[next((i for i,(u,v) in enumerate(zip(p["tokens"],q["tokens"])) if u!=v),
                            None if p["tokens"]==q["tokens"] else min(len(p["tokens"]),len(q["tokens"])))
                            for p,q in zip(ra,rb,strict=True)]
    return out

def main(path,det):
    tests=[(DK/"smoke_joint01",DK/"joint01"),(DK/"smoke_joint01",R/"b0_smoke01")]
    if det:tests.append((R/"b0_smoke02",R/"b0_smoke03"))
    res=[compare(a,b) for a,b in tests]
    assert all(x["same_initial_batch"] for x in res)
    if det:assert res[-1]["parameter_l2"]==0 and res[-1]["same_first_step"]
    print(res)
    dump(path,dict(comparisons=res,updated=0,api=0))
if __name__=="__main__":
    main(R/sys.argv[1],len(sys.argv)>2)
