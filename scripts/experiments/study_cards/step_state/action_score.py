"""Scoring for the internal action policy. Record the response set, not only action-token accuracy."""
from collections import defaultdict,Counter
import numpy as np
from .io import use,read,write,sha,lines,rows
from . import DIR,ROOT,SEED

def verify(row):
    tokens=row['tokens'];trace=np.array(row['trace'])
    assert len(tokens)==3 and trace.shape==(3,5) and np.isfinite(trace).all()
    assert np.all((trace[:,3]>=0)&(trace[:,3]<=1.00001))
    assert tokens==[16+int(trace[0,:3].argmax()),15+int(trace[1,:3].argmax()),15+int(trace[2,:3].argmax())]
    assert row['action']==''.join(str(k-15) for k in tokens)
    return int(np.array_equal(trace[:,4],tokens)),trace[:,3].tolist()

def decode(src,outputs,arms):
    results={(v['i'],v['order'],v['arm']):v for v in outputs}
    assert len(results)==len(outputs)==len(src)*len(arms)*2
    cases=[]
    for x in src:
        observed={}
        for arm in arms:
            normal=[];unrestricted=[];masses=[]
            for order in range(2):
                o=results[x['i'],order,arm]
                raw,m=verify(o)
                normal.append(o['action'] if not order else o['action'][0]+o['action'][1:][::-1])
                unrestricted.append(raw);masses.append(m)
            target=x['code']
            observed[arm]=dict(outputs=normal,unrestricted=unrestricted,mass=masses,
                both=all(v==target for v in normal),consistent=normal[0]==normal[1],
                math=all(v[0]==target[0] for v in normal),links=all(v[1:]==target[1:] for v in normal),
                invented=any(j=='1' and g!='1' for v in normal for j,g in zip(v[1:],target[1:])),
                wrongfact=any((j=='1' and not ok) or (j=='2' and ok) for v in normal for j,ok in zip(v[1:],x['correct'])),
                abstain=all(v[1:]=='00' for v in normal))
        cases.append(dict(**{k:x[k] for k in ('i','u','q','qs','code','correct','old','part','cluster','current')},
            mismatched=x['eq'][1]!=x['eq'][2],divergent=('0' in x['code'][1:] and x['code'][1:]!='00'),pred=observed))
    return cases

def paired(rows,left,right,B=5000):
    d=np.array([int(e['pred'][left]['both'])-int(e['pred'][right]['both']) for e in rows])
    out=dict(win=int((d==1).sum()),loss=int((d==-1).sum()),n=len(rows),diff=float(d.mean()))
    for key in ('u','cluster'):
        group,g=np.unique([e[key] for e in rows],return_inverse=True)
        k=len(group);tot=np.bincount(g);y=np.bincount(g,d)
        w=np.random.default_rng(SEED).multinomial(k,np.full(k,1/k),size=B)
        out[key]=dict(n=k,ci=np.quantile((w@y)/(w@tot),[.025,.975]).tolist(),equal_weight=float(np.mean(y/tot)),
                     drop=[float((d.sum()-y[j])/(len(rows)-tot[j])) for j in range(k) if k>1])
    return out

def summary(cases,contrasts):
    arms=list(cases[0]['pred']);stats={}
    for arm in arms:
        xs=[x['pred'][arm] for x in cases]
        a={k:sum(bool(x[k]) for x in xs) for k in ('both','consistent','math','links','invented','wrongfact','abstain')}
        a['per_order']=[sum(x['outputs'][j]==r['code'] for x,r in zip(xs,cases)) for j in range(2)]
        a['unrestricted']=sum(all(x['unrestricted']) for x in xs)
        a['raw_pass']=sum(all(x['unrestricted']) and x['both'] for x in xs)
        a['mass']=np.array([x['mass'] for x in xs]).mean((0,1)).tolist()
        stats[arm]=a
    return dict(n=len(cases),people=len(set(x['u'] for x in cases)),items=len(set(x['q'] for x in cases)),
       clusters=len(set(x['cluster'] for x in cases)),arms=stats,
       pairs={l+'-'+r:paired(cases,l,r) for l,r in contrasts})

def run(out,panel,folder,first=None):
    from .transport import validate
    ps=rows(use(panel,'samples.jsonl'))
    inputs=read(use(panel,'checks.json'))
    original=[x for x in rows(use(inputs['source'],'samples.jsonl')) if x['part']=='pilot']
    cut=inputs['pilot'];seq=[];nr=0
    for f in ([first,folder] if first else [folder]):
        p,r,s,cfg,done=validate(f)
        assert s['panel']==sha(use(panel,'samples.jsonl')) and s['files']['policy_gpu.py']==sha(DIR/'policy_gpu.py')
        assert done['updates']==0 and done['base']==s['base']
        expect=ps[:cut] if s['mode']=='pilot' else ps[cut:]
        batch=rows(r/'actions.jsonl')
        assert len(batch)==len(expect)==done['n']==s['n']
        assert rows(p/'tasks.jsonl')==expect
        for a,b in zip(batch,expect,strict=True):
            assert all(a[k]==b[k] for k in ('i','order','arm')) and a['n']==len(b['ids'])
        seq+=batch;nr=len(batch)
    cases=decode(original if first else original[:cut//6],seq,['public','teacher','swap'])
    lines(out/'samples.jsonl',cases)
    pairs=[('teacher','public'),('teacher','swap')]
    stat=summary(cases,pairs)
    write(out/'metrics.json',stat)
    if first:
        sub={k:summary(v,pairs) for k,v in [('excluded_smoke',cases[cut//6:]),
          ('swapped',[x for x in cases if x['mismatched']]),('cross',[x for x in cases if x['divergent']]),
          ('nontrivial',[x for x in cases if x['code'][1:]!='00'])] if v}
        write(out/'sensitivity.json',sub)
    r=stat['arms'];t=r['teacher']
    eligible=bool(first) and all(t['both']>r[a]['both'] and all(x>=y for x,y in zip(t['per_order'],r[a]['per_order'])) for a in ('public','swap'))
    write(out/'verified.json',dict(n=nr,total=len(seq),worker=sha(DIR/'policy_gpu.py'),panel=sha(use(panel,'samples.jsonl')),
         eligible=eligible,api=0))
    print(eligible,{k:(x['per_order'],x['both'],x['math'],x['links'],x['raw_pass']) for k,x in r.items()})
