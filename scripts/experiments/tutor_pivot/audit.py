"""Audit actual generated prefixes and paired, unedited continuations."""
from .prepare import *
from ..tutor_order.audit import diagnose
from ..tutor_admit.assess import blind
from ..tutor_claim.audit import verify_output

def check_event(t,plain,other,action,tok):
    q,good,bad=facts(t)
    seq=plain['tokens'];new=other['tokens'];record=other['event']
    n=next((i for i in range(1,min(36,len(seq))) if eligible(tok.decode(seq[:i],skip_special_tokens=False),good,bad)),None)
    if n is None:
        assert record is None and seq==new
        return None
    assert n==record['index'] and seq[:n]==new[:n]==record['prefix']
    assert seq[n]==record['natural'] and new[n]==record['token']==action
    assert (seq!=new)==record['changed']==(seq[n]!=action)
    assert 0<=record['probability']<=1 and record['gap']>=0
    return dict(i=t['i'],q=q,opening=tok.decode(seq[:n]),before=tok.decode([seq[n]]),proposed=tok.decode([action]),**record)

def audit(o,stage):
    root=o.parent/stage;src=o.parent/(stage+'_in');d=root/'result'
    assert read(root/'returned.json')==dict(rc='0',sha=digest(root/'return.tar'))
    m=read(src/'manifest.json');c=read(d/'config.json');done=read(d/'done.json')
    assert c['stage']==stage==m['stage'] and digest(src/'manifest.json')==c['input']
    assert done['entry']==digest(root/'worker.py')
    assert c['seed']==m['seed']==1216 and c['plan']==m['plan']==digest(o.parent/'准入.md')
    assert c['parent']==m['parent']==digest(START)==done['version']
    ref=read(A/'read01/result/config.json')
    for k in ['base','parent','code','bf16','torch','tf','peft']:assert ref[k]==c[k]
    for path,hashes in [(src,m['files']),(d,done['sha']),(root,m['code']),(HERE,m['code'])]:
        for f,h in hashes.items():assert digest(path/f)==h
    assert c['lr']==done['api']==done['steps']==0 and done['batches']==[12,12,7] and done['penalty']==1.05
    ts0,ts=cohort();tok=Tokenizer.from_file(str(TOK));ev=evidence(ts0)
    assert rows(src/'pool.jsonl')==ts and rows(src/'sources.jsonl')==ev
    z=[select(ev,j,tok) for j in range(1,4)]
    assert z==read(src/'scores.json')
    policy=dict(plain=None,initial=z[0][0]['token'],pooled=z[-1][0]['token'])
    assert policy==m['policy']
    for t,x,y in zip(ts0[:12],rows(A/'read01/result/parent_F.jsonl')[:12],rows(d/'replay.jsonl'),strict=True):
        verify_output(t,y,tok,192);assert x['tokens']==y['tokens']
    data={k:rows(d/(k+'.jsonl')) for k in policy}
    checked={};summ={}
    for k,ys in data.items():
        events=[]
        for t,x,y in zip(ts,data['plain'],ys,strict=True):
            verify_output(t,y,tok,192)
            if k!='plain':
                result=check_event(t,x,y,policy[k],tok)
                if result:events.append(result)
        checked[k]=events
        summ[k]=dict(n=len(ys),empty=sum(not x['content'] for x in ys),events=len(events),changed=sum(x['changed'] for x in events))
    assert [x['prefix'] for x in checked['initial']]==[x['prefix'] for x in checked['pooled']]
    print(summ)
    o.mkdir();diagnose(o,ts);write(o/'events.json',checked);write(o/'counts.json',summ);blind(o,ts,data)
if __name__=='__main__':audit(Path(sys.argv[1]),sys.argv[2])
