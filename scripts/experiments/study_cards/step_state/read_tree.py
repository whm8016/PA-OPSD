"""A three-decision code is small enough to enumerate. Keep direct decoding and enumeration separate."""
from itertools import product
import numpy as np
from scipy.special import log_softmax,logsumexp
from .io import rows,read,write,lines,use,sha
from .action_score import verify
from .transport import validate

PATHS=np.array(list(product(range(3),repeat=3)))
NODES=np.stack((np.zeros(27,int),1+PATHS[:,0],4+PATHS[:,0]*3+PATHS[:,1]),axis=1)
def prefix(seq):
    a,b,_=seq
    return np.array([0,1+a,4+a*3+b])

def encoded(s):return [int(s[0])-1,int(s[1]),int(s[2])]
def code(seq):return str(seq[0]+1)+str(seq[1])+str(seq[2])
def order(s,rev):return s[0]+s[1:][::-1] if rev else s

def tree(record):
    x=np.array(record['nodes'])
    assert x.shape==(13,5) and np.isfinite(x).all() and np.all((x[:,3]>=0)&(x[:,3]<=1.00001))
    return log_softmax(x[:,:3],axis=-1)

def greedy(t):
    a=int(t[0].argmax());b=int(t[1+a].argmax());c=int(t[4+3*a+b].argmax())
    return [a,b,c]

def logprob(t):
    score=t[NODES,PATHS].sum(-1)
    assert abs(float(logsumexp(score)))<1.e-6
    return score

def verify_rows(z,expected,lattice=True,greedy0=True):
    records={}
    for e in expected:
        k=(e['i'],e['order'],e['arm']);assert k not in records
        records[k]={'n':len(e['ids'])}
    if lattice:
        for v in rows(z/'tree.jsonl'):
            k=(v['i'],v['order'],v['arm'])
            assert records[k]['n']==v['n'] and 'nodes' not in records[k]
            t=tree(v);logprob(t)
            records[k].update(nodes=v['nodes'],log=t,tree_code=code(greedy(t)),error=v['check'])
    if greedy0:
        for v in rows(z/'greedy.jsonl'):
            k=(v['i'],v['order'],v['arm'])
            assert records[k]['n']==v['n'] and 'direct' not in records[k]
            verify(v)
            records[k].update(direct=v,greedy=v['action'])
    assert all(('nodes' in x)==lattice and ('direct' in x)==greedy0 for x in records.values())
    return records

def validated(folder):
    p,r,s,cfg,done=validate(folder)
    assert not done['updates'] and done['fixed'] and done['base']==s['base']
    assert done['models']=={k:'base' if v=='base' else v['state'] for k,v in s['models'].items()}
    tasks=rows(p/'tasks.jsonl');assert len(tasks)==done['n']
    models=dict(s['models'])
    if done['teachers']:models['teacher']=True
    data={};info={}
    for model in models:
        selected=[e for e in tasks if (e['arm']=='public')==(model!='teacher')]
        rec=verify_rows(r/model,selected,s['lattice'],s['greedy'])
        data[model]=rec
        v=dict(n=len(rec))
        if s['lattice'] and s['greedy']:
            v['direct_difference']=sum(x['tree_code']!=x['greedy'] for x in rec.values())
        if s['lattice'] and s['smoke']:
            v['uncached']=max(x['error'] for x in rec.values() if x['error']!=None)
            assert v['uncached']<=1.
        info[model]=v
    return data,info,s
def run(out,folder):
    data,metrics,s=validated(folder)
    lines(out/'samples.jsonl',[dict(model=m,i=k[0],order=k[1],arm=k[2],n=v['n']) for m,z in data.items() for k,v in z.items()])
    meta=dict(folder=folder,metrics=metrics,models=s['models'],train_code=s['src'],mode=s['mode'],smoke=s['smoke'],
              panel=s['panel'],base=s['base'],batch=s['branch_batch'])
    write(out/'verified.json',meta)
    print(len(data),list(metrics.items())[:4])
