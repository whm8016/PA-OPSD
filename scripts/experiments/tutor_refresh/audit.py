"""Reconstruct every supervised token locally and check paired controls."""
from .review import *
from ..tutor_branch.source import truth
import math
def audit(o,stage):
    b=o.parent;o.mkdir();base=b/stage;inp=b/(stage+'_in');d=base/'result'
    rc=read(base/'returned.json')
    assert rc['rc']=='0' and rc['sha']==digest(base/'return.tar')
    m,c,z=[read(x) for x in [inp/'manifest.json',d/'config.json',d/'done.json']]
    assert z['entry']==digest(base/'worker.py') and c['input']==digest(inp/'manifest.json')
    assert c['parent']==m['parent']==digest(PRE/'weights01/live3/adapter_model.safetensors')
    assert c['base']==read(REF/'config.json')['base'] and c['code']==read(REF/'config.json')['code']
    assert m['seed']==c['seed']==1216 and m['lr']==c['lr']==1e-5 and c['stage']==m['stage']==stage
    assert c['plan']==m['plan']==digest(b/'预注册.md') and z['arms']==m['arms']
    for root,hs in [(inp,m['files']),(d,z['hashes']),(base,m['code'])]:
        for k,h in hs.items():assert digest(root/k)==h
    tok=Tokenizer.from_file(str(TOK))
    ts,dev,extra,rep=[rows(inp/(k+'.jsonl')) for k in ('train','dev','extra','replay')]
    short=m['kind']=='short';n=1 if short else 6
    assert extra==extra_items(ts,dev)
    vs=[ts]
    def verify(name,data,limit=192):
        vals=rows(d/(name+'.jsonl'))
        for t,v in zip(data,vals,strict=True):verify_output(t,v,tok,limit)
        return vals
    assert verify('base_round1',ts,80)==rows(REF/'base_round1.jsonl')
    if short:
        assert [x['tokens'] for x in verify('restore',rep)]==[x['expected'] for x in rep]
        dev=dev[:12]
    else:
        for j in [2,3]:
            review=read(b/f'review{j}.json')
            if j==3:assert review==read(d/'third.json')
            vs.append(check(vs[-1],d/f'refresh_round{j}.jsonl',review,tok))
        assert read(d/'first.json')['sha']==m['fork']['sha'] and read(d/'fork.json')==read(d/'restored.json')
        assert verify('once_round3',ts,80)==rows(d/'refresh_round3.jsonl')
    weights=read(d/'weights.json');assert weights==rows(REF/'feedback.jsonl')[0]['weights']
    stats={};shifts=[];outputs=[];mismatch={}
    grad=rows(d/'grad.jsonl');steps=rows(d/'steps.jsonl');actual=rows(d/'actual.jsonl')
    assert len(actual)==len(grad)==4*len(steps)==(4 if short else 32)
    for j,step in enumerate(steps):
        arm='refresh' if j<6 else 'once'
        k=j+1 if j<6 else j-1
        r=(k-1)//2
        start=((k-1)%2)*4
        data=vs[r if arm=='refresh' else 1][start:start+4]
        assert step['tag']==arm and step['step']==k and step['round']==r+1
        assert step['lr']==1e-5 and step['grad']>0 and step['delta']>0 and step['people']==[t['i'] for t in data]
        acc=0.
        for l,t in enumerate(data):
            a=actual[j*4+l];v=grad[j*4+l]
            assert a['i']==v['i']==t['i'] and a['tag']==v['tag']==arm and a['step']==v['step']==k
            assert v['err']<2e-6 and math.isclose(v['scale']*4,weights[str(t['i'])])
            pos,neg1,neg2=v['nll']
            assert abs(v['loss']-pos-.25*sum(math.log1p(math.exp(pos-u)) for u in (neg1,neg2)))<1e-5
            acc+=v['scale']*v['loss']
            if v['shift'] is not None:shifts.append(v['shift'])
            for tr,w,labels,g in zip(t['traces'],a['traces'],v['labels'],v['grad'],strict=True):
                assert w=={u:tr[u] for u in ('prefix','step','target')}
                assert [x for x in labels if x!=-100]==w['step'] and tok.decode(w['step'])==w['target']
                assert sum(g)>0 and all(u==0 for x,u in zip(labels,g,strict=True) if x==-100)
        assert abs(step['loss']-acc)<1e-6
    assert shifts and max(shifts)<2.5
    for i,x in enumerate(steps[:min(2,n)]):
        ref=rows(REF/'steps.jsonl')[i]
        assert x==dict(ref,tag='refresh')
    for arm in m['arms']:
        receipt=read(d/(arm+'_receipt.json'))
        assert receipt['steps']==n and receipt['frozen'] and receipt['delta']>0
        seq=[x for x in actual if x['tag']==arm or x['step']<=4]
        plus=sum(len(x['traces'][0]['step']) for x in seq)
        neg=sum(len(t['step']) for x in seq for t in x['traces'][1:])
        assert (plus,neg)==((84,76) if short else (549,435))
        stats[arm]=dict(receipt,plus=plus,negative=neg)
    for arm in m['arms']+([] if short else ['base',*m['refs']]):
        panels=[('dev',dev)]
        if arm in m['arms']:panels.append(('train',ts))
        if not short:panels.append(('extra',extra))
        for typ,people in panels:
            out=verify(arm+'_'+typ,people)
            if typ=='dev' and arm not in m['arms']:
                old=rows(REF/f'{arm}_dev.jsonl')
                mismatch[arm]=[t['i'] for t,x,y in zip(dev,out,old,strict=True) if x!=y]
            for t,x in zip(people,out,strict=True):
                y=x['content']
                outputs.append(dict(typ=typ,arm=arm,i=t['i'],q=facts(t)[0],text=y,limit=len(x['tokens'])==192,template=bool(truth(t,y)),empty=not y.strip()))
    for v in outputs:add(o/'raw.jsonl',v)
    summary=dict(passed=True,stage=stage,n=len(outputs),arms=stats,err=max(x['err'] for x in grad),shift=max(shifts),mismatch=mismatch,api=0,raw=digest(o/'raw.jsonl'))
    write(o/'passed.json',summary);print(summary)
if __name__=='__main__':audit(Path(sys.argv[1]),sys.argv[2])
