"""Independent direct reading on historical batches, before any fitting."""
from common import *
from precise import Precise
from within_edges import CHANNELS,EMB
from structure_edges import bank
from scipy.spatial.distance import cosine
from itertools import groupby
def run(out,name='contrast_edges01'):
    root=source(name);p=Precise(labels=False);tab=bank('catalogue02')
    sign(out,[root/'status.json',source('catalogue02')/'items.jsonl',EMB])
    checkfile(EMB,read(root/'inputs.json')[str(EMB.relative_to(ROOT))])
    data=read(EMB);vectors={q:np.array(data[str(q)]) for q in p.bank};del data
    rng=np.random.default_rng(785);results=[]
    def same(i,j):
        a,b=tab[p.q[i]],tab[p.q[j]]
        if a['cluster']==b['cluster']:return None
        k=a['math'];h=b['math']
        if key=='semantic':return float(1-cosine(vectors[p.q[i]],vectors[p.q[j]]))
        if key=='path':return bool(set(a['paths'])&set(b['paths']))
        if not h or not k:return None
        if key=='operation':return h['op']==k['op']
        if not h['goal_key'] or not k['goal_key'] or k['op']!=h['op']:return None
        return h['condition']==k['condition'] and h['goal_key']==k['goal_key']
    for key in CHANNELS:
        with np.load(root/(key+'.npz')) as z:
            r,c,h,start,row,ct,last,recent=[z[k] for k in ('r','c','h','start','row','count','last','recent')]
        assert (np.diff(r)>=0).all() and np.array_equal(row,r[start])
        chosen=np.unique(np.r_[rng.choice(p.first,100,replace=False),rng.choice(p.i[ct>0],150,replace=False)])
        for i in chosen:
            events=p.groups[p.u[i]-1]
            earlier=[j for j in events if p.observed[j] and p.t[j]<p.t[i]]
            expected={}
            for t,group in groupby(earlier,key=lambda j:p.t[j]):
                label={j:value for j in group if (value:=same(i,j)) is not None}
                if not label:continue
                lo=min(label.values());hi=max(label.values())
                if hi==lo:continue
                plus=[j for j,x in label.items() if x==hi];minus=[j for j,x in label.items() if x==lo]
                expected[t]={**{k:1/len(plus) for k in plus},**{k:-1/len(minus) for k in minus}}
            left,right=np.searchsorted(r,[i,i+1])
            sel=dict(zip(c[left:right],h[left:right]))
            gold={j:v for group in expected.values() for j,v in group.items()}
            assert sel==gold and len(expected)==ct[i]
            if expected:
                assert p.t[last[i]]==max(expected)
                a,b=np.searchsorted(row,[i,i+1]);recent_times=p.t[c[start[a:b][recent[a:b]]]]
                assert np.array_equal(sorted(expected)[-3:],recent_times)
            else:assert last[i]==-1
            results.append(dict(i=i,channel=key,batches=len(expected),edges=len(gold)))
    lines(out/'samples.jsonl',results)
    x=dict(n=len(results),comparisons=sum(k['batches'] for k in results),edges=sum(k['edges'] for k in results),verified=True)
    save(out/'verified.json',x);print(x)
