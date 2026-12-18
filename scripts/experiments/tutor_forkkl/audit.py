from .plan import *
import math,numpy as np
from collections import Counter
def aggregate(ys):
    du={};rate={}
    for h in ys[0]['distance']:
        du[h]=sum(sum(x['distance'][h])/(2*len(x['roll']))**2 for x in ys)
    # This is exact decomposition in logit space for the *same* parent and prefix.
    a,b,d=du['generic'],du['skill'],du['increment']
    assert math.isclose(du['shared']+.25*d,(a+b)/2,rel_tol=2e-6)
    rate=dict(cos=(a+b-d)/(2*math.sqrt(a*b)),split=d/(2*(a+b)),copy=du['copy']/((a+b)*.5))
    n=sum(len(x['roll']) for x in ys)
    for g,s,name in [('generic','skill','different'),('generic','plain','generic_change'),('skill','plain','skill_change'),('copy','plain','copy_change')]:
        rate[name]=sum(sum(x!=y for x,y in zip(v['top'][g],v['top'][s],strict=True)) for v in ys)
    for k in ARMS:
        hit=[x['candidate'][k] for x in ys if k in x['candidate']]
        rate[k]=dict(n=len(hit),aligned=sum(x['probs'][k]>x['probs']['copy'] for x in hit),
            mean={a:np.mean([x['probs'][a] for x in hit]).item() if hit else None for a in ('plain','generic','skill','copy')})
    return dict(n=n,pupils=len(ys),**rate)
def audit(o,stage):
    b=o.parent;root=b/stage;src=b/(stage+'_in');d=root/'result'
    assert read(root/'returned.json')==dict(rc='0',sha=digest(root/'return.tar'))
    m=read(src/'manifest.json');c=read(d/'config.json');done=read(d/'done.json')
    assert c['stage']==m['stage']==stage and c['input']==digest(src/'manifest.json')
    assert digest(START)==c['parent']==m['parent'] and m['source']==digest(BASE/'fit05/result/trace.jsonl')
    assert c['plan']==m['plan']==digest(b/'方案.md')
    for k in ['parent','base','code','seed','bf16','torch','tf','peft']:assert c[k]==read(BASE/'fit05/result/config.json')[k]
    assert m['code']['worker.py']==digest(HERE/'worker.py')==done['entry']
    for path,files in [(root,m['code']),(src,m['files']),(d,done['sha'])]:
        for k,h in files.items():assert digest(path/k)==h
    assert done['steps']==done['api']==c['lr']==0
    train=list(inputs());assert train==rows(src/'train.jsonl')
    ys=rows(d/'score.jsonl');assert len(ys)==72
    repl=[];pos=[]
    for t,chain in zip(train,[ys[j:j+3] for j in range(0,72,3)],strict=True):
        for x,k in zip(chain,['plain',*ARMS],strict=True):
            assert t['id']==x['id'] and x['path']==k and t['paths'][k]==x['roll']
            for frame in ['top','distance','observed','kl']:
                for arr in x[frame].values():assert len(arr)==len(x['roll']) and np.isfinite(arr).all()
            if 'replay' in x:
                a=x['replay'];b0=x['old']
                repl.append(dict(i=t['i'],k=k,**{key:a[key]-b0[key] for key in a}))
            for arm in ARMS:
                j=common(x['roll'],t['advice'][arm])
                if j<min(len(t['advice'][arm]),len(x['roll'])):
                    v=x['candidate'][arm]
                    assert v['j']==j and v['token']==t['advice'][arm][j]
                else:assert arm not in x['candidate']
        pos.append(dict(i=t['i'],a=common(*t['advice'].values()),r=common(t['paths']['generic'],t['paths']['skill'])))
    print('replay',repl)
    assert len(repl)==4 and all(z['match']==0 and abs(z['loss'])<1e-6 and abs(z['grad'])<1e-7 for z in repl)
    out={}
    for k in ['plain',*ARMS]:
        g=[x for x in ys if x['path']==k];z=aggregate(g)
        out[k]=z;print(k,z)
    o.mkdir()
    for x in pos:add(o/'common.jsonl',x)
    for x in ys:add(o/'student.jsonl',dict(i=x['i'],path=x['path'],**aggregate([x])))
    write(o/'passed.json',dict(passed=True,stats=out,replay=repl,score=digest(d/'score.jsonl')))
if __name__=='__main__':audit(Path(sys.argv[1]),sys.argv[2])
