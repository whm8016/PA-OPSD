"""Evaluate the original draft's marked edit interval. Never project old scores onto new text."""
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from .fit import SEEDS,MODES,apply
from .pack import card,load,rows,write,digest,dump,REF
from ..tutor_signal.score import boot
GOLD=Path('data/pa_opsd/tutor_scope_20261216/ranges.txt')
def truth(root):
    h,b,*items=GOLD.read_text('utf8').splitlines()
    assert h=='# '+digest(root/'pack01/blind.jsonl') and b=='# '+digest(root/'fit01/decisions.jsonl')
    ranges={i:(h,m) for i,h,m in (map(int,line.split()) for line in items)}
    assert len(ranges)==len(items)==140
    return ranges
def expand(t):
    keys=defaultdict(list)
    for k,v in t['pick'].items():
        name=k
        for seed in SEEDS:name=name.replace('_'+str(seed),'')
        keys[name].append(v)
    assert all(len(a)==1 or len(a)==5 for a in keys.values())
    return keys
def run(out):
    out.mkdir();root=out.parent;src=root/'fit01'
    assert all(digest(src/k)==v for k,v in load(src/'done.json')['hashes'].items())
    ranges=truth(root)
    d=rows(root/'pack01/dev.jsonl');pred=rows(src/'decisions.jsonl')
    cols=['success','lost','remains','exact','near','cited','credible','deleted','late_number','suffix_bytes']
    hist=defaultdict(list);cases=[];new_wrong=[];time=[]
    for x,t in zip(d,pred,strict=True):
        assert x['i']==t['i'] and x['id']==t['id'] and x['text']==t['original']
        i=x['i'];h,m=ranges[i]
        assert 0<=h<=len(x['c']) and 1<=m<=len(x['c'])
        now,old=card(x['public'])
        f=t['fact']
        if f['q'] is not None:
            refs=[u for u in old if u['q']==f['q']]
            assert refs and all(r['ok']==f['ok'] for r in refs) and f['q']!=now['q']
            assert REF.findall(f['lead'])==[f['q']] and ('没有答对' in f['lead'])==(not f['ok'])
            if not f['ok']:new_wrong.append(i)
        orig=[r for r in old if any(r['q'] in a for a in x['refs'])]
        if '刚才' in x['text'] and orig and min(r['age'] for r in orig)>86400:time.append(i)
        info={}
        for method,options in expand(t).items():
            values=[]
            for k in options:
                assert 0<=k<=len(x['c'])
                a=apply(x,f,k,method=='keep')
                suff=''.join(x['c'][k:])
                assert a.endswith(suff) and (method=='keep' or t['answers'][str(k)]==a)
                ok=0<h<=k<m;late=any(x['refs'][k:])
                vals=[ok,k>=m,k<h,h==k,0<h<=k+1 and k<m+1,
                    method!='keep' and f['q'] is not None,ok and f['q'] is not None,
                    len(x['text'])-len(suff),late,len(suff.encode())]
                values.append(vals)
            hist[method].append(np.mean(values,axis=0))
            info[method]=[v[0] for v in values]
        cases.append(dict(i=i,q=x['q'],h=h,m=m,ref=t['lo'],possible=h<m,extra=h>t['lo'],image='image_' in now['stem'],ok=info))
    write(out/'people.jsonl',cases)
    q=[t['q'] for t in d];metrics={}
    selectors=dict(all=np.ones(140,dtype=bool),extra=np.array([t['extra'] for t in cases]),text=np.array([not t['image'] for t in cases]),
                   possible=np.array([t['possible'] for t in cases]))
    tables={k:np.array(v) for k,v in hist.items()}
    for group,mask in selectors.items():
        metrics[group]=dict(n=int(mask.sum()),q=len(set(np.array(q)[mask])),summary={k:dict(zip(cols,x[mask].sum(0).round(6).tolist())) for k,x in tables.items()})
    pair={}
    for alt in ['dynamic_3','all','transition']:
        pair[alt]={k:boot(q,tables[alt][:,0]-v[:,0]) for k,v in tables.items()}
    for name,x in metrics['all']['summary'].items():
        if name.startswith('dynamic') or not name.endswith(('_1','_2')):
            print(name,x['success'],x['lost'],x['remains'],x['credible'],metrics['extra']['summary'][name]['success'])
    print('subset',[(k,v['n']) for k,v in metrics.items()],'wrong facts recalled',len(new_wrong),'recency risk',len(time))
    dump(out/'metrics.json',dict(metrics=metrics,pair=pair,wrong_recalled=new_wrong,possible_recency=time,labels=digest(GOLD),entry=digest(Path(__file__)),
                   cases=digest(out/'people.jsonl'),model=digest(src/'done.json'),api=0))
if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
