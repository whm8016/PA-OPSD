"""Re-evaluate direct first-position logit derivatives only; no training or API calls."""
import sys,statistics
from . import R,rows,read,lines,dump,sha,hidden
from .panel import get_plan
from .data import verify_probe

def compute(p,q,a,b,n):
    """A unit negative-gradient step on free logits before clipping, averaging people, parameterization, and Adam."""
    assert n>=1 and a!=b
    pnew=float(p[a]-p[b])
    qnew=float(q[a]-q[b])
    ce=1-pnew
    kd=qnew-pnew
    return dict(ce_first=ce,kl=kd,ce_average=ce/n,mix_average=(ce/n+kd)/2,
          both_first=(ce+kd)/2,break_even=(-kd/(ce/n-kd) if kd<0 else 0.))

def run(dest):
    from safetensors import safe_open
    import torch
    torch.set_num_threads(1)
    dest.mkdir()
    get_plan();verify_probe()
    raw=R/"probe_fit01/result/decisions.safetensors"
    previous=rows(R/"cross02/exact.jsonl")
    corrected={(x["i"],x["test"]):x for x in previous}
    audit=[]
    with safe_open(raw,framework="pt",device="cpu") as f:
        for row in rows(R/"probe.jsonl"):
            for y in row["eligible"]:
                key=str(row["i"])+"_"+y["name"]+"_"
                p=f.get_tensor(key+"public").double()
                q=f.get_tensor(key+"feedback").double()
                z=corrected[row["i"],y["name"]]
                a=y["a"][0];b=y["b"][0];n=len(y["a"])
                assert a==z["new"] and b==z["old"]
                assert float(q[a]-q[b])==z["feedback"] and float(p[a]-p[b])==z["public"]
                audit.append(dict(i=row["i"],qid=row["question"],test=y["name"],n=n,k=y["k"],
                      a=a,b=b,**compute(p.softmax(-1),q.softmax(-1),a,b,n)))
    lines(dest/"details.jsonl",audit)
    summary={}
    for scope in ("action","local"):
        ls=[x for x in audit if x["test"]==scope]
        fields=["ce_average","kl","mix_average","both_first"]
        summary[scope]=dict(n=len(ls),length=statistics.median(x["n"] for x in ls),
               reverse={k:[x["i"] for x in ls if x[k]<-1e-10] for k in fields},
               tied={k:[x["i"] for x in ls if abs(x[k])<=1e-10] for k in fields})
    assert summary["action"]["n"]==36 and summary["local"]["n"]==6
    dump(dest/"verified.json",dict(verified_panel=128,input=sha(raw),details=sha(dest/"details.jsonl"),cpu="float64",
            scope="idealized free logits, same prefix, individual, no optimizer",steps=0,additional_forward=0,
            calls=0,summary=summary))
    print(summary)

if __name__=="__main__":
    hidden();run(R/sys.argv[1])
