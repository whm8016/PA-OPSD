"""Keep the online replay logic intact. On this host, independently recover the active first logits with the other SFT copy."""
import json
from boot import torch,net,tr,read,tok,out,parent,warm,cfg
from live_math_gpu import evaluate

@torch.inference_mode()
def check():
    assert cfg["arm"]=="math_replay"
    net.set_adapter("default")
    net.requires_grad_(False)
    net.eval()
    records=[json.loads(t) for t in (out/"teacher.jsonl").read_text("utf8").splitlines()]
    for i,(x,r) in enumerate(zip(read("inputs"),records,strict=True)):
        assert x["id"]==r["id"] and r["i"]==i
        p=tr.op.ids(tok,x["active"])
        assert p==r["prompts"]["active"]
        seq=x["path"]
        n=x["first"]
        s=tr.op.logits(net,p,seq)[n]
        lp=float(s.float().log_softmax(0)[seq[n]])
        assert not s.requires_grad and s.shape==(152064,)
        assert int(s.argmax())==r["top"] and lp==r["first_lp"]
        tr.append(out/"second_teacher.jsonl",dict(i=i,first=len(p)+n-1,lp=lp,top=int(s.argmax()),at=seq[n]))
        if (i+1)%16==0:print("independent first",i+1,flush=True)
    net.set_adapter("default")
    warm.audit(net,parent,initial=True)
    assert not any(p.grad is not None for p in net.parameters())
    print("snapshot and independent copy agree",len(records),flush=True)

if __name__=="__main__":
    evaluate()
    check()
