"""Match continuation ids exactly. Extra distribution measures are descriptive, never targets."""
import json,time
import torch
import lib,choices
from gpu_shared import execute,append,check_model,initialize,read,save

def measure(a,b,y):
    # a is student, b is teacher. Include all vocabulary rows of the HF head.
    s=a.float().log_softmax(-1)
    t=b.float().log_softmax(-1)
    ps,pt=s.exp(),t.exp()
    kl=(pt*(t-s)).sum(-1)
    weight=torch.ones_like(kl)
    weight[:8]=3
    weight/=weight.sum()
    l=(weight*kl).sum().item()
    assert abs(l-lib.loss_fn(a,b,"forward").item())<1e-5
    v=torch.arange(len(y),device=s.device)
    ids=torch.tensor(y,device=s.device)
    return dict(n=len(y),loss=l,kl=kl.tolist(),weight=weight.tolist(),s_top=s.argmax(-1).tolist(),
        t_top=t.argmax(-1).tolist(),s_logp=s[v,ids].tolist(),t_logp=t[v,ids].tolist(),
        s_H=(-(ps*s).sum(-1)).tolist(),t_H=(-(pt*t).sum(-1)).tolist(),
        grad=(weight*torch.linalg.vector_norm(ps-pt,dim=-1)).tolist())

@torch.no_grad()
def probe(net,tok,tasks,ys,meta,out,cfg):
    net.eval()
    for x,y in zip(tasks,ys,strict=True):
        assert len(y)<=meta["cap"] and not set(cfg["stops"]).intersection(y[:-1])
        prompts={a:x["messages"][a]["prompt"] for a in meta["arms"]}
        d=dict(i=x["i"],q=x["q"],tokens=y,content=tok.decode(y,skip_special_tokens=True),
                ended=bool(y and y[-1] in cfg["stops"]),prompts=prompts,trace={},check={})
        if y:
            h={arm:lib.logits(net,p,y) for arm,p in prompts.items()}
            assert all(z.shape==(len(y),net.config.vocab_size) for z in h.values())
            pairs={t:("raw",t) for t in meta["arms"][1:]}
            pairs.update(g_to_d=("guided","donor"),d_to_g=("donor","guided"))
            for k,(a,b) in pairs.items():
                d["trace"][k]=measure(h[a],h[b],y)
            del h
        for what,pieces in choices.candidates(x).items():
            t=choices.contrast(tok,pieces)
            margins={}
            for arm,ids in prompts.items():
                z=lib.logits(net,ids+t["prefix"],[t["right"]])[0].float()
                good,bad=z[t["right"]].item(),z[t["wrong"]].item()
                margins[arm]=dict(right=good,wrong=bad,diff=good-bad)
            d["check"][what]=dict(t,logits=margins)
        append(out/"raw.jsonl",d)
        print(x["i"],len(y),d["ended"],round(d["trace"].get("quote",{}).get("loss",-1),4),flush=True)

def run(out,base,adapter):
    net,tok,meta,cfg,static=initialize(out,base,adapter)
    rows=[json.loads(r) for r in read("tasks.jsonl").splitlines()]
    assert [x["i"] for x in rows]==meta["ids"] and not cfg["trainable"]
    for x in rows:
        for a,m in x["messages"].items():
            assert m["arm"]==a and m["i"]==x["i"] and m["order"]=="forward"
            assert tok.apply_chat_template(m["public"],add_generation_prompt=True,tokenize=True)==m["prompt"]
    choices.validate()
    start=time.time()
    b=meta["batch"]
    for j in range(0,len(rows),b):
        batch=rows[j:j+b]
        ys=lib.sample(net,tok,[x["messages"]["raw"]["prompt"] for x in batch],meta["cap"],False)
        probe(net,tok,batch,ys,meta,out,cfg)
    fixed=check_model(net,meta["snapshot"],static,False)
    save(out/"done.json",dict(n=len(rows),api=0,steps=0,fixed=fixed,elapsed=time.time()-start,
                              peak=torch.cuda.max_memory_allocated()))

if __name__=="__main__":
    execute(run)
