"""Independent primary endpoint, re-read original raw strings and match IDs."""
from .panel import *
import numpy as np
from collections import Counter
from ..citation_value.replay import first
def run(out,stage=''):
    out.mkdir()
    v=verify(BASE/stage);report=load(BASE/stage/'results.json')['nonempty']
    runs={'prior':CV/'probe02/result','new':BASE/'fit01/result'}
    assert v['source']==sha(runs['new']/'done.json')
    for r in runs.values():verify(r)
    m=read(CV/'probe_panel01/mapping.jsonl')
    sample=read(BASE/'panel01/dev.jsonl')
    side=read(BASE/stage/'paired.jsonl')
    arms=['uniform','fixed','plain','paired']
    result={}
    for arm in arms:
        older=arm in ['uniform','fixed']
        f=runs['prior' if older else 'new']/(arm+'_mix.jsonl')
        rows=read(f)
        assert len(rows)==560
        chosen=[]
        for i,(z,x,t) in enumerate(zip(m,sample,side,strict=True)):
            alt=rows[i*4:i*4+4]
            assert {p['id'] for p in alt}=={x['id']}=={t['id']}
            assert all(p['content']==t[arm][k]['text'] for k,p in zip(VIEWS,alt))
            h=split(x)[1][H]
            if not h:
                assert z['already_empty'] and alt[:2]==alt[2:]
                continue
            ids={int(s.split(']')[0][1:]) for s in h if s.endswith('结果: 正确')}
            ids-={int(s.split(']')[0][1:]) for s in h if not s.endswith('结果: 正确')}
            ids.discard(int(x['q']))
            a,b=[first(p['content'],int(z['stem']+k)) for p,k in zip(alt[:2],'27')]
            same=a==b and a in ids
            no=all(first(p['content'],-1)<0 for p in alt[2:])
            joint=no and same
            assert [same,no,joint]==[t[arm]['metrics'][k] for k in ['same','no_id','joint']]
            chosen.append(dict(i=i+1,q=x['q'],same=same,blank=no,joint=joint))
        assert len(chosen)==136 and len({u['q'] for u in chosen})==90
        assert sum(r['joint'] for r in chosen)==report[arm]['joint']
        result[arm]=chosen
    checks={}
    for arm in arms[:-1]:
        a,b=result[arm],result['paired']
        d=np.array([int(v['joint'])-int(u['joint']) for u,v in zip(a,b,strict=True)])
        ids=[v['q'] for v in b]
        means=np.array([d[np.array(ids)==k].mean() for k in sorted(set(ids))])
        loo=np.array([d[np.array(ids)!=k].mean() for k in sorted(set(ids))])
        n=report['paired_vs_'+arm]['joint']
        assert np.isclose(n['mean'],d.mean()) and n['pos']==(d>0).sum() and n['neg']==(d<0).sum()
        checks[arm]=dict(counts=dict(Counter(map(str,d))),equal_question=means.mean(),leave_one=[loo.min(),loo.max()])
    print(checks)
    save(out/'results.json',checks)
    save(out/'done.json',dict(code=sha(Path(__file__)),source=sha(BASE/stage/'done.json'),api=0,hashes={'results.json':sha(out/'results.json')}))
if __name__=='__main__':run(BASE/sys.argv[1],sys.argv[2])
