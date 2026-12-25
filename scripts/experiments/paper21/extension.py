"""Bind vetted expert continuations and preserve causal, token-exact cuts."""
from . import O,R,DK,P,read,rows,sha
from ..tutor_harness20.design import tokenizer
EXPERT=O/'expert21_20261220_r1'
def expert():
    link=read(R/'expert_binding.json')
    d=EXPERT/link['name']
    assert d.parent==EXPERT and sha(d/'verified.json')==link['sha']
    v=read(d/'verified.json')
    assert all(sha(d/(a+'.jsonl'))==v['arms'][a]['sha'] for a in ('oec','first','full','fallback'))
    assert sha(d/'index.jsonl')==v['index']
    return d

def fit_extend(arm,fit):
    assert arm in ('oec','first','full')
    d=expert()
    data=rows(d/(arm+'.jsonl'))
    backup=rows(d/'fallback.jsonl')
    old=rows(DK/'demo01/result/rollouts.jsonl')
    other=rows(d/'full.jsonl')
    first=rows(d/'first.jsonl')
    draft=rows(DK/'draft.jsonl')
    info=rows(d/'index.jsonl')
    tok=tokenizer()
    assert len(data)==128
    for x,b,u,z,q,y,r,i in zip(data,backup,old,fit,other,first,draft,info,strict=True):
        assert x['id']==b['id']==u['id']==z['id']==r['id']==i['id']
        assert all(x[k]==z[k] for k in ('public','teacher','prediction'))
        assert b['gold']==u['tokens'] and all(b['keep'])
        assert q['gold']==y['gold'] and all(a<=c for a,c in zip(y['keep'],q['keep'],strict=True))
        assert len(x['keep'])==len(x['gold']) and set(x['keep'])<={0,1} and any(x['keep'])
        if i['decision']=='X' or (i['decision']=='O' and arm!='oec'):
            assert x==b
            continue
        pos=x['keep'].index(1)
        assert pos==i['cut'] and pos>0 and x['gold'][:pos]==r['tokens'][:pos]
        assert all(v==1 for v in x['keep'][pos:pos+sum(x['keep'])])
        assert x['gold'][-1]==151645 and x['keep'][-1]==int(arm!='first')
        assert tok.decode(x['gold'][:-1],skip_special_tokens=False)==x['content']
    return data

def indices(arm,data):
    if arm not in ('oec','first','full'):return list(range(4))
    d=expert()
    idx=rows(d/'index.jsonl')
    candidates=[i for i,x in enumerate(idx) if x['decision']=='C']
    assert candidates
    take=[max(candidates,key=lambda i:idx[i]['cut']),max(candidates,key=lambda i:len(data[i]['gold']))]
    if arm=='oec':take.extend([i for i,x in enumerate(idx) if x['decision']=='O'][:1])
    take+=[i for i,x in enumerate(idx) if x['decision']=='X'][:1]
    return list(dict.fromkeys(take+candidates+list(range(4))))[:4]
