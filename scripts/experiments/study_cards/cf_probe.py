"""No update. Audit teacher change on archived rollouts with a punctuation control."""
import json
import sys
from pathlib import Path

def foil(tok,r):
    whole=tok.decode(r['g'])
    assert tok.encode(whole,add_special_tokens=False)==r['g']
    assert r['ref'][:-1] and tok.decode(r['ref'][:-1]) in whole
    txt=tok.decode(r['ref'][:-1])
    pos=len(tok.decode(r['ref'][:r['pivot']]))
    variants=[]
    for j,c in enumerate(txt):
        if c not in '，？':continue
        new=txt[:j]+{'，':',','？':'?'}[c]+txt[j+1:]
        v=tok.encode(whole.replace(txt,new),add_special_tokens=False)
        assert v!=r['g']
        single=len(v)==len(r['g']) and sum(a!=b for a,b in zip(v,r['g']))==1
        variants.append((not single,abs(j-pos),j,v))
    multi,dist,idx,v=min(variants)
    return v,dict(single=not multi,dist=dist,index=idx,mark=txt[idx])

def run(out,arms):
    from cf_train import init,op,records,data,write
    import torch
    out.mkdir()
    m,tok,rev=init()
    rows=records(tok)
    control=[foil(tok,r) for r in rows]
    data.write_json(out/'config.json',dict(arms=arms,revision=rev,script=data.digest(Path(__file__)),
        control=[d for v,d in control],train=data.digest(Path('train.jsonl'))))
    m.train()
    with torch.no_grad(),m.disable_adapter():
        for arm in arms:
            record=list(data.read_jsonl(Path(arm)/'rollouts.jsonl'))
            assert rows==list(data.read_jsonl(Path(arm)/'inputs.jsonl'))
            for i,(r,z,(punct,ctrl)) in enumerate(zip(rows,record,control,strict=True)):
                assert z['id']==r['id']
                s=z['tokens']
                def prob(ctx):
                    return op.logits(m,ctx,s).float().log_softmax(-1).exp()
                p=prob(r['g'])
                d=p-prob(r['n'])
                tv=d.abs().sum(-1)*.5
                px=(p-prob(punct)).abs().sum(-1)*.5
                error=(tv-torch.tensor(z['tv'],device=p.device)).abs().max().item()
                assert error<1e-4,error
                top=d.argmax(-1).tolist()
                low=d.argmin(-1).tolist()
                write(out/(arm+'.jsonl'),dict(id=r['id'],error=error,tv=tv.tolist(),punct=px.tolist(),
                    high=top,low=low,words=[tok.decode([x]) for x in top],**ctrl))
                del p,d,tv,px
                if not i%20:print(arm,i+1,error,flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2:])
