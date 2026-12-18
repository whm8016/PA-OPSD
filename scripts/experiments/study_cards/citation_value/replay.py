"""Read the raw logs independently. Evaluate copying, matched wrong neighbours and paired differences."""
from .pack import *
from ..time_binding.pack import PACK,q,split,H
import numpy as np
def first(text,num):
    for v in text.split('[')[1:]:
        n,sep,_=v.partition(']')
        if sep and n.isdecimal() and int(n)!=num:return int(n)
    return -100000
def run(out,stage):
    out.mkdir()
    p=BASE/'probe_panel01'
    receipt=verify(BASE/stage)
    raw,=[d for d in BASE.glob('probe[0-9][0-9]/result/done.json') if sha(d)==receipt['source']]
    prod=raw.parent
    assert receipt['api']==verify(prod)['updates']==0
    results=load(BASE/stage/'results.json')['all']
    detail=read(BASE/stage/'paired.jsonl')
    meta=read(p/'mapping.jsonl')
    dev=read(TB/'full_panel01/dev.jsonl')
    train=read(PACK/'train.jsonl')
    seen={int(q(split(x)[0])) for x in train}|{int(q(h)) for x in train for h in split(x)[1][H]}|{int(v) for x in train for v in mentioned(x['reference'])}
    novel=np.array([not any(int(x['stem']+d) in seen for d in '123678') for x in meta])
    signals={};arms={}
    for arm in ['uniform','fixed']:
        dist={}
        for typ in ['visible','empty']:
            z=[];deltas=Counter()
            for d,other in [('2','7'),('7','2')]:
                name=typ+d
                grp=read(p/(name+'.jsonl'))
                ans=read(prod/(arm+'_'+name+'.jsonl'))
                series=[]
                for x,m,a,u,c in zip(grp,meta,ans,detail,dev,strict=True):
                    assert a['id']==m['id']==x['id']==c['id']==u['id']
                    assert a['prompt']==x['prompt'] and set(x)=={'public','id','prediction','prompt'}
                    num=int(m['stem']+d)
                    assert x['public'][1]['content'].startswith('当前题\n['+str(num)+']')
                    f=first(a['content'],num)
                    delta=f-num
                    s=int(abs(delta)==1)-int(abs(f-int(m['stem']+other))==1)
                    rec=u[arm][name]
                    assert a['content']==rec['text']
                    assert s==rec['net'] and (int(rec['first']) if rec['first'] else -100000)==f
                    if f>0:deltas[delta]+=1
                    series.append(s)
                z.append(series)
            vals=np.array(z)
            signals[arm,typ]=vals.mean(axis=0)
            r=results[arm][typ]
            assert int((vals==1).sum())==r['adjacent'] and int((vals==-1).sum())==r['other']
            assert int((vals==1).all(0).sum())==r['both']
            assert np.isclose(vals.mean(),r['rate']['mean'])
            dist[typ]=dict(most=deltas.most_common(6),novel_own=int((vals[:,novel]==1).sum()),novel_other=int((vals[:,novel]==-1).sum()))
        w=signals[arm]=signals[arm,'empty']-signals[arm,'visible']
        assert np.isclose(w.mean(),results[arm]['withdrawal']['mean'])
        dist['novel_delta']=w[novel].mean()
        arms[arm]=dist
    diff=signals['fixed']-signals['uniform']
    assert np.isclose(diff.mean(),results['amplification']['mean'])
    print(int(novel.sum()),arms)
    save(out/'done.json',dict(arms=arms,n=int(novel.sum()),novel=[m['number'] for m,y in zip(meta,novel) if y],
        novel_questions=len({m['q'] for m,y in zip(meta,novel) if y}),novel_delta=diff[novel].mean(),
        code=sha(Path(__file__)),source=sha(BASE/stage/'done.json'),api=0))
if __name__=='__main__':run(BASE/sys.argv[1],sys.argv[2])
