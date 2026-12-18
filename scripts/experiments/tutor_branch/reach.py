"""A decision is revisited if the free trajectory has the entire conditioning prefix."""
from .paths import *
def visits(prefix,step,rollout):
    # predicting token k needs only the tokens through k-1
    j=common(prefix+step,rollout)
    return max(0,min(len(step),j-len(prefix)+1,len(rollout)-len(prefix)))
def run(out,probe=False):
    out.mkdir()
    b=out.parent
    xs=read(b/'probe01_in/lessons.json')
    old={(r['arm'],r['i']):r for r in rows(b/'paths01/labeled.jsonl')}
    updates={(r['stage'],r['i']):r for r in rows(b/'paths01/updates.jsonl') if r['role']=='own'}
    hist=tuple(read(b/'probe01_in/manifest.json')['snapshots'])
    if probe:
        assert read(b/'audit_probe02/passed.json')['passed']
        forced={(r['model'],r['batch'],r['i']):r for r in rows(b/'probe01/result/forced.jsonl')}
    data=[]
    for j,g in enumerate(xs):
        k=j//2
        ss=rows(PRE/f'phase0{k+1}/result/steps.jsonl')[j%2]
        for x,i,labels,grad in zip(g,ss['people'],ss['labels'],ss['grad'],strict=True):
            p,y=x['prefix'],x['step']
            assert i==x['i'] and [a for a in labels if a!=-100]==y
            w=grad[-len(y):]
            assert w[0]>0 and not any(grad[:-len(y)])
            v=[visits(p,y,old[n,i]['tokens']) for n in HIST]
            assert v[k]==1
            r=dict(i=i,batch=j,round=k+1,n=len(y),visits=v,after=v[k+1],status=updates[k+1,i]['after'],
                grad_first=w[0],grad2_fraction=w[0]**2/sum(a*a for a in w))
            if probe:
                l,h=[forced[name,j,i] for name in hist[k:k+2]]
                for field,a in [('first',0),('suffix',1),('whole',0)]:
                    z=[row['loss'][a:1 if field=='first' else None] for row in (l,h)]
                    r[field]=[sum(t)/len(t) for t in z]
                r.update(top=h['argmax'][0]==y[0],prior=h['margin']>0)
            add(out/'trace.jsonl',r);data.append(r)
    result={}
    for label,group in [('all',data)]+[(s,[r for r in data if r['status']==s]) for s in ['ok','bad','unclear']]:
        mean=lambda xs:sum(xs)/len(xs)
        info=dict(n=len(group),tokens=sum(r['n'] for r in group),post_visits=sum(r['after'] for r in group),
           reached=dict(Counter(r['after'] for r in group)),first_grad2_pct=100*mean([r['grad2_fraction'] for r in group]))
        if probe:
            for f in ['first','suffix','whole']:
                vals=[r[f] for r in group]
                info[f]=[mean(t) for t in zip(*vals)]+[sum(a>c for a,c in vals)]
            info['top']=sum(r['top'] for r in group)
            info['prior']=sum(r['prior'] for r in group)
        result[label]=info;print(label,info)
    write(out/'summary.json',dict(rows=result,source=digest(b/'probe01_in/lessons.json'),entry=digest(__file__)))
if __name__=='__main__':run(Path(sys.argv[1]),'probe' in sys.argv)
