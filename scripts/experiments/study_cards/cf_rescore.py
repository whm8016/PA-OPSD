"""Frozen public reader. No gold, teacher reference or semantic ratings."""
import json
from pathlib import Path
def contexts(chat):
    sysmsg,user=chat
    u=user['content']
    a='当前错题\n';b='\n学生之前答对的旧题\n';c='\n教学方法：'
    assert u.startswith(a)
    now,t=u[len(a):].split(b)
    old,end=t.split(c)
    assert old and now
    def msg(x,y):
        return [sysmsg,dict(user,content=a+x+b+y+c+end)]
    assert msg(now,old)==chat
    return [chat,msg(now,'（题干略）'),msg('（题干略）',old)]
def pick(row):
    x,y,z=row['mean_logp']
    return min(x-y,x-z)
def evaluate(model,tok,rows,where):
    import torch
    from cf_train import op,ids,write
    stops=model.generation_config.eos_token_id
    stops={stops} if isinstance(stops,int) else set(stops or [tok.eos_token_id])
    with torch.no_grad(),model.disable_adapter():
        for i,(arm,r) in enumerate(rows):
            p=[ids(tok,m) for m in contexts(r['chat'])]
            assert p[0]==r['prompt'] and len(set(map(tuple,p)))==3
            seq=r['tokens']
            if seq[-1] in stops:seq=seq[:-1]
            assert tok.decode(seq,skip_special_tokens=True)==r['content']
            assert seq and not set(seq)&stops
            def score(ctx):
                target=torch.tensor(seq,device='cuda')
                x=op.logits(model,ctx,seq).float().log_softmax(-1)
                return x.gather(1,target[:,None]).flatten().cpu().tolist()
            vals=[score(m) for m in p]
            record=dict(arm=arm,id=r['id'],logp=vals,mean_logp=[sum(v)/len(v) for v in vals])
            write(where,dict(record,value=pick(record)))
            if i%32==0:print(i,arm,flush=True)
def main(name):
    from cf_train import init,data,write
    out=Path(name);out.mkdir()
    inputs=[]
    hashes={}
    for arm in ('cf_42','cf_314','online_42','online_314'):
        f=Path(arm)/'generate/responses.jsonl'
        hashes[arm]=data.digest(f)
        inputs.extend((arm,r) for r in data.read_jsonl(f) if r['selected'])
    assert len(inputs)==316
    model,tok,rev=init()
    model.eval()
    data.write_json(out/'config.json',dict(model=rev,inputs=hashes,script=data.digest(Path(__file__))))
    evaluate(model,tok,inputs[:2],out/'pilot.jsonl')
    pilot=list(data.read_jsonl(out/'pilot.jsonl'))
    assert len(pilot)==2 and all(len(set(x['mean_logp']))==3 for x in pilot)
    evaluate(model,tok,inputs,out/'values.jsonl')
    rows=list(data.read_jsonl(out/'values.jsonl'))
    assert rows[:2]==pilot
    export(rows,out,write)

def export(rows,out,write):
    for group in ('cf','online'):
        a,b=[[x for x in rows if x['arm']==group+'_'+str(seed)] for seed in [42,314]]
        for x,y in zip(a,b,strict=True):
            assert x['id']==y['id']
            write(out/'picks.jsonl',dict(id=x['id'],group=group,arm=(y if pick(y)>pick(x) else x)['arm']))
if __name__=='__main__':
    import sys
    main(sys.argv[1])
