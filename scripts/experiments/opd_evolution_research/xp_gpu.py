"""Matched teacher replay on unmodified rollouts and their fixed mathematical demonstrations."""
from pathlib import Path
import json,time
import torch
import gpu_shared as gs
import tutor_steps as steps
from gpu import save

@torch.no_grad()
def run(out,base,adapter):
    net,tok,pin,cfg,static=gs.initialize(out,base,adapter,False)
    assert cfg["trainable"]==0 and not net.training and pin["planned_updates"]==0
    torch.use_deterministic_algorithms(True)
    tasks=[json.loads(s) for s in Path("tasks.jsonl").read_text("utf8").splitlines()]
    assert pin['size']==len(tasks)
    total=count=0
    t=time.time()
    for j,x in enumerate(tasks):
        ids=x["ids"];n=len(ids)
        assert 1<=n<=224 and not set(ids[:-1])&set(cfg["stops"])
        assert (ids[-1] in cfg["stops"])==x["ended"]
        assert list(x["contexts"])==["visible","continue","neutral","lesson"]
        assert len(x["contexts"]["neutral"]["ids"])==len(x["contexts"]["lesson"]["ids"])
        for arm,item in x["contexts"].items():
            p=item["ids"]
            assert p==tok.apply_chat_template(item["messages"],tokenize=True,add_generation_prompt=True)
            test=steps.probe_shift(net,p,ids) if j==0 else None
            logits=steps.full_logits(net,p,ids)
            assert logits.shape==(n,net.config.vocab_size) and not logits.requires_grad
            a=torch.tensor(ids,device=logits.device)
            lp=logits.log_softmax(-1).gather(1,a[:,None]).flatten()
            assert torch.isfinite(lp).all() and torch.allclose(-lp,torch.nn.functional.cross_entropy(logits,a,reduction="none"))
            gs.append(out/"lp.jsonl",dict(idx=x["idx"],q=x["q"],arm=arm,offset=len(p)-1,n=n,
                    lp=lp.tolist(),shift=test))
            del logits,lp
            total+=n
            count+=1
        if j%10==0 or j+1==len(tasks):print(j+1,len(tasks),count,total,round(time.time()-t,1),flush=True)
    end=gs.check_model(net,pin["snapshot"],static,False)
    save(out/"done.json",dict(api=0,updates=0,teacher=end,unchanged=True,n=count,terms=total,
            seconds=time.time()-t,peak=torch.cuda.max_memory_allocated()))

if __name__=="__main__":gs.execute(run)
