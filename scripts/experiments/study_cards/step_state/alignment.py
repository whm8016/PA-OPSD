"""Teacher alignment with the observed target on the same sampled prefixes, never the gold prefix."""
from collections import defaultdict
from scipy.special import softmax,log_softmax
import numpy as np
from .io import rows,read,lines,use,write,sha
from .transport import validate
import math
def records(source):
    p,r,s,cfg,done=validate(source)
    task={x['i']:x for x in rows(p/'tasks.jsonl')}
    for arm in done['arms']:
        allrows=rows(r/arm/'steps.jsonl')
        for step in allrows:
            if 'kl' not in step:continue
            a=step['kl']
            st=np.array(a['student']);te=np.array(a['teacher'])
            y=np.array(step['label'])-[16,15,15]
            pref=np.array(step['sample'])-[16,15,15]
            p=softmax(st,-1);q=softmax(te,-1)
            grad=p-q;direc=p-np.eye(3)[y]
            # Compare both losses on the same rollout, not two different histories.
            assert np.max(np.abs(grad*a['weight']/a['n']-np.array(a['grad'])))<1e-6
            for j,i in enumerate(step['ids']):
                assert task[i]['label']==''.join(str(k-15) for k in step['label'][j])
                for pos in range(3):
                    g=grad[j,pos];d=direc[j,pos];k=y[j,pos];truth=int(k)
                    val=float(g@d)
                    tbest=int(q[j,pos].argmax());sbest=int(p[j,pos].argmax())
                    yield dict(rep=s['rep'],arm=arm,i=i,j=pos,step=step['step'],
                       ok=bool(np.array_equal(pref[j,:pos],y[j,:pos])),target=truth,teacher=tbest,student=sbest,
                       student_nll=-float(log_softmax(st[j,pos])[k]),teacher_nll=-float(log_softmax(te[j,pos])[k]),
                       teacher_at=float(q[j,pos,k]),student_at=float(p[j,pos,k]),
                       dot=val,cosine=val/max(1.e-20,float(np.linalg.norm(g)*np.linalg.norm(d))),
                       conflict=int(val<0),delta=float(q[j,pos,k]-p[j,pos,k]),l2=float(g@g))

def describe(values):
    n=len(values)
    assert n>0
    mu={k:float(np.mean([x[k] for x in values])) for k in ('teacher_nll','student_nll','teacher_at','student_at','dot','cosine','conflict','delta','l2')}
    return dict(mu,n=n,teacher_correct=sum(x['target']==x['teacher'] for x in values),
        student_correct=sum(x['target']==x['student'] for x in values),bad=sum(x['conflict'] for x in values),
        more=sum(x['delta']>0 for x in values),prefix_ok=sum(x['ok'] for x in values))

def run(out,*folders):
    data=[];cfg={}
    for folder in folders:
        verified=read(use(folder,'verified.json'))
        assert verified['passed']
        cfg[folder]=dict(seed=verified['seed'],validation=sha(use(folder,'verified.json')),source=verified['source'])
        data.extend(records(verified['source']))
    lines(out/'samples.jsonl',data)
    groups=defaultdict(list)
    for e in data:
        for rep in ('all',str(e['rep'])):
            for pos in (str(e['j']),('old' if e['j']>0 else 'current')):
                for ok in ('total','on' if e['ok'] else 'off'):
                    groups['/'.join([e['arm'],rep,pos,ok])].append(e)
    agg={k:describe(v) for k,v in groups.items()}
    write(out/'metrics.json',agg)
    write(out/'checks.json',cfg)
    for key,value in agg.items():
        if '/all/old/' in key:
            print(key,value['n'],value['teacher_correct'],value['student_correct'],value['bad'],round(value['delta'],4),flush=True)
