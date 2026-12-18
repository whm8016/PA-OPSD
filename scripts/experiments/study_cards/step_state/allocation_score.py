"""Rollup of actual history against conditional redraws at unchanged historical totals."""
import numpy as np
from .metrics import compare,draw,means,group
from .io import rows,lines,read,write,sha,use
from . import SEED
from .results import groups

def paired(data,lab,B):
    y=np.array([r['y'] for r in data])[:,None]
    p=np.array([[x['p'][lab+'1']]+[x['p'][lab+'r'+str(j)] for j in range(1,6)] for x in data])
    loss=-np.log(np.where(y==1,p,1.-p))
    D=loss[:,:1]-loss[:,1:]
    u=group([e['u'] for e in data]);c=group([e['cluster'] for e in data])
    vals=means(D,u).mean(0)
    delta=D.mean(axis=1,keepdims=True)
    active=np.abs(delta[:,0])>1e-10
    ci=draw(delta,u,c,B) if B else {}
    return dict(n=len(data),users=int(u.max()+1),drawn=5,changed=int(active.sum()),
                point=float(vals.mean()),per_draw=vals.tolist(),**{k:v[0].tolist() for k,v in ci.items()})

def run(out,source,base):
    baseline=groups(base)
    pairs=[('C1','C0'),('U1','U0'),('C1','L'),('C0','L'),('C1','U1')]
    cfg=dict(source=sha(use(source,'predictions.jsonl')),original=sha(use(base,'predictions.jsonl')),seed=SEED,B=3000)
    for k,data in groups(source).items():
        origin={x['i']:x for x in baseline[k]}
        for x in data:
            ref=origin[x['i']]
            assert x['u']==ref['u'] and x['q']==ref['q'] and x['y']==ref['y']
            x['p']['L']=ref['p']['L']
        result=compare(data,pairs,3000)
        result['redraw']={key:paired(data,key,3000) for key in ('C','U')}
        sub={}
        for name,cond in [('leaf',lambda w:w[0]>0),('tags',lambda w:w[1]>0),('text',lambda w:w[2]>0),
                     ('template',lambda w:w[3]>0),('format',lambda w:w[4]>0),('math',lambda w:w[5]>0)]:
            a=[x for x in data if cond(x['support'])]
            sub[name]=dict(n=len(a),loss=compare(a,[],0)['loss'] if len(a)>5 and len(set(r['y'] for r in a))==2 else {})
        result['subsets']=sub
        write(out/(k+'.json'),result)
        lines(out/(k+'_samples.jsonl'),[dict(i=x['i'],support=x['support']) for x in data])
        print(k,result['n'],result['delta']['C1-C0']['point'],result['delta']['C1-C0']['both'],
                    result['redraw']['C']['point'],result['redraw']['C']['both'],flush=True)
    write(out/'checks.json',cfg)
