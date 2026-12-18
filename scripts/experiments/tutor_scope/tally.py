"""Verify 2nd-source scope and side effects conditional on the frozen decisions."""
import sys
from pathlib import Path
import numpy as np
from .pack import rows,load,write,digest,dump,card
from .score import truth,GOLD,expand,boot
def measure(root,out):
    src=root/'transfer01'
    assert all(digest(src/k)==v for k,v in load(src/'done.json')['hashes'].items())
    label=GOLD.with_name('sft.txt')
    a,b,*lines=label.read_text('utf8').splitlines()
    assert a=='# '+digest(src/'sft_raw.jsonl') and b=='# '+digest(src/'sft.jsonl')
    result={}
    for name in ['base','sft']:
        gold=truth(root) if name=='base' else {i:(h,m) for i,h,m in (map(int,k.split()) for k in lines)}
        docs=rows(src/(name+'_raw.jsonl'));d=rows(src/(name+'.jsonl'))
        assert len(d)==len(gold)==(140 if name=='base' else 50)
        q=[z['q'] for z in d]
        if name=='sft':assert len(set(q))==50
        cols=['success','lost','remains','without_history_edited','intact','fact_success','loose','strict','changed']
        raw=[];arrays={}
        for x,t in zip(docs,d,strict=True):
            assert x['id']==t['id'] and x['i']==t['i']
            i=t['i'];h,m=gold[i];n=len(x['c'])
            assert 0<=h<=n and 1<=m<=n
            now,old=card(x['public'])
            f=t['fact']
            if f['q']:
                matches=[r for r in old if r['q']==f['q']]
                assert matches and all(r['ok']==f['ok'] for r in matches)
                assert f['lead'].startswith(max(r['stamp'] for r in matches)[:10]) and ('没有答对' in f['lead'])==(not f['ok'])
            values={}
            for key,options in expand(t).items():
                scores=[]
                for k in options:
                    text=t['answers'][str(k)]
                    tail=''.join(x['c'][k:])
                    assert text==(f['lead']+'\n'+tail if k else x['text'])
                    ok=0<h<=k<m
                    scores.append([ok,k>=m,h>k,h==0 and k>0,k<m,ok and bool(f['q']),
                        h>0 and h<=k+1 and k<=m and k>0,0<h==k<m,k>0])
                values[key]=np.mean(scores,axis=0).tolist()
                arrays.setdefault(key,[]).append(values[key])
            raw.append(dict(i=i,q=t['q'],h=h,m=m,values=values))
        write(out/(name+'.jsonl'),raw)
        agg={k:dict(zip(cols,np.sum(v,axis=0).round(4).tolist())) for k,v in arrays.items()}
        for k,z in agg.items():
            if k in ['anchor','ref','transition','early','sentence','all','peer_1','peer_2'] or k.endswith('_3'):
                print(name,k,z['success'],z['lost'],z['remains'],z['fact_success'],z['strict'])
        print('eligible',sum(h>0 for h,m in gold.values()),'possible',sum(0<h<m for h,m in gold.values()))
        result[name]=dict(summary=agg,with_history=sum(h>0 for h,m in gold.values()),possible=sum(0<h<m for h,m in gold.values()),
            comparisons={m:{k:boot(q,np.array(arrays[m])[:,0]-np.array(x)[:,0]) for k,x in arrays.items()} for m in ['peer_3','early']})
    dump(out/'metrics.json',dict(result=result,labels=[digest(GOLD),digest(label)],model=digest(src/'done.json'),entry=digest(Path(__file__))))
if __name__=='__main__':
    assert __debug__
    out=Path(sys.argv[1]);out.mkdir();measure(out.parent,out)
