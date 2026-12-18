"""Unseal only the development measurements for fixed, hashed predictions."""
from pathlib import Path
import sys,hashlib
from collections import Counter,defaultdict
import numpy as np
from .fit import ROOT,V,SG,PACK,NAMES,ACQ,SEEDS,LABEL,rows,load,write,dump,digest
from ..study_cards.lesson_rank.evaluate import bind
from ..study_cards.harness.cross_scores import vector,bounds
from ..tutor_signal.score import boot

A=ROOT/'tutor_signal_20261216_r1'
def sig(s):return hashlib.sha256(s.encode()).hexdigest()
def expand(row):
    groups=defaultdict(list)
    for k,i in row['choice'].items():
        group=k
        for seed in SEEDS:
            if '_'+str(seed)+'_' in k:group=k.replace('_'+str(seed)+'_','_')
        groups[group].append((k,i))
    assert all(len(t) in (1,5) for t in groups.values())
    return groups

def eval7(root,out):
    data=rows(root/'seven.jsonl')
    review=rows(A/'pool01/panel.jsonl')
    solved=rows(A/'joint01/people.jsonl')
    details=[];per=defaultdict(list)
    for x,y,z in zip(data,review,solved,strict=True):
        assert x['i']==y['i']==z['i'] and x['q']==y['q']==z['q']
        obs=[]
        for k,h,f in zip(x['arms'],x['hash'],x['flags'],strict=True):
            m=y['candidates'][k]
            assert sig(m['text'])==h and m['outside']==f['outside'] and z['success'][k]==int(m['tag']=='P' and f['ok'])
            obs.append(np.array([z['success'][k],m['tag']=='P',m['tag'][0]=='E',m['tag'][0]=='U',f['outside'],f['ok'],len(m['text'])],float))
        for method,picks in expand(x).items():
            vals=[]
            for key,i in picks:
                if not key.startswith(('open_','prm_open','short_open')) and key!='parent':
                    assert i in (x['eligible'] or [0])
                delta=obs[i]-obs[0]
                vals.append([*obs[i],int(i!=0),max(0.,delta[0]),max(0.,-delta[0]),max(0.,delta[1]),max(0.,-delta[1])])
            per[method].append(np.mean(vals,axis=0))
        details.append(dict(i=x['i'],q=x['q'],choices=x['choice'],scores=x['prm'],flags=x['flags'],arms=x['arms'],
            labels=[y['candidates'][k]['tag'] for k in x['arms']],strict=[z['success'][k] for k in x['arms']]))
    write(out/'seven.jsonl',details)
    q=[x['q'] for x in data];cols=['strict','math','errors','unknown','outside','cite','chars','changed','up','down','math_up','math_down']
    val={k:np.array(arr) for k,arr in per.items()}
    agg={k:dict(zip(cols,a.sum(0).round(5).tolist())) for k,a in val.items()}
    for k,x in agg.items():
        assert abs(x['strict']-x['up']+x['down']-30)<1e-6 and abs(x['math']-x['math_up']+x['math_down']-43)<1e-6
    groups=load(A/'joint01/results.json')
    assert agg['parent']['strict']==groups['values']['base']['total']==30
    contrasts={}
    for k in ('adaptive_3','cautious_adaptive_3','full','prm','short'):
        contrasts[k]={b:{j:boot(q,val[k][:,i]-val[b][:,i]) for j,i in [('strict',0),('math',1)]}
            for b in ('parent','short','prm','frozen_3','geometry_3','random_3','variance_3','full','first','short_train_3','reverse_3')}
    print('7 strict math wrong unsure outside switches up down')
    for k,m in agg.items():
        if not k.endswith(('_1','_2')) or k.startswith('adaptive_'):
            print(k,*(m[z] for z in ('strict','math','errors','unknown','outside','changed','up','down')))
    return dict(summary=agg,versus=contrasts)

def six(root,out):
    d=rows(root/'six.jsonl')
    pub=rows(PACK/'public.jsonl')
    scores,receipts=bind(pub,load(PACK/'manifest.json'))
    dump(out/'receipts.json',receipts)
    prior=SG/'score01/natural_pairs.jsonl'
    assert digest(prior)==load(SG/'score01/done.json')['hashes'][prior.name]
    pairs={r['j']:r for r in rows(prior)}
    details=[];values=defaultdict(list);hits=defaultdict(list)
    for i,(x,t) in enumerate(zip(d,pub,strict=True)):
        assert x['arms']==NAMES and x['id']==t['id'] and x['hash']==list(map(sig,t['texts'])) and x['i']==i+1
        s={k:c.get(t['id']) for k,c in scores.items()}
        item=dict(i=i+1,q=x['q'],id=x['id'],score=s,choice=x['choice'],arms=NAMES)
        details.append(item)
        for m,g in expand(x).items():
            vals=[];pair=[]
            for k,j in g:
                if x['skip']:assert j==0
                a=dict(source={'method':NAMES[j],'parent':NAMES[0]},scores=s)
                abslo,abshi=bounds(a,{'method':1})
                lo,hi=bounds(a,{'method':1,'parent':-1})
                vals.append([abslo[4],abshi[4],lo[4],hi[4],j!=0,s[NAMES[j]] is None,x['flags'][j]['outside'],x['flags'][j]['ok']])
                if i in pairs and k in x['gains']:
                    assert pairs[i]['qid']==x['q']
                    sign=1 if pairs[i]['tags'][0]=='P' else -1
                    margin=sign*(x['gains'][k][2]-x['gains'][k][3])
                    pair.append(float(margin>0)+.5*(margin==0))
            if pair:hits[m].append(float(np.mean(pair)))
            values[m].append(np.mean(vals,axis=0))
        if i in pairs:
            for name,score in [('prm',x['prm']),('short',[-z for z in x['lengths']])]:
                margin=(score[2]-score[3])*(1 if pairs[i]['tags'][0]=='P' else -1)
                hits[name].append(float(margin>0)+.5*(margin==0))
    assert len(d)==140 and len(pairs)==23 and all(len(y)==23 for y in hits.values())
    write(out/'six.jsonl',details)
    q=[x['q'] for x in d]
    agg={}
    for k,b in values.items():
        a=np.array(b)
        agg[k]=dict(bounds=a[:,:2].mean(0).tolist(),delta=a[:,2:4].mean(0).tolist(),changed=float(a[:,4].sum()),missing=float(a[:,5].sum()),
                    outside=float(a[:,6].sum()),safe=float(a[:,7].sum()),pair_wins=float(sum(hits[k])) if k in hits else None,
                    interval=[boot(q,a[:,2])[1],boot(q,a[:,3])[2]])
        if k in ('parent','adaptive_3','frozen_3','full','short','prm'):print('6',k,agg[k])
    return agg

def run(out):
    out.mkdir()
    root=out.parent/'fit02'
    d=load(root/'done.json')
    assert d['labels']==digest(LABEL) and d['entry']==digest(Path(__file__).with_name('fit.py'))
    assert all(digest(root/k)==v for k,v in d['hashes'].items())
    result=eval7(root,out)
    result['six']=six(root,out)
    result['sources']={str(f):digest(f) for f in [root/'done.json',A/'pool01/panel.jsonl',A/'joint01/people.jsonl',Path(__file__),*out.iterdir()]}
    dump(out/'metrics.json',result)

if __name__=='__main__':
    assert __debug__
    run(Path(sys.argv[1]))
