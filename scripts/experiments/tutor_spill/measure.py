"""Estimate paired shifts on other questions. Never use repaired strings as deployment prompts."""
from .train import *
import numpy as np

def diff_ci(values,eligible,questions):
    # [seed, digit, student]. One draw per question shared across all intervention cells.
    q,j=np.unique(questions,return_inverse=True)
    n=len(q)
    row=np.random.default_rng(1216).multinomial(n,[1/n]*n,size=10000)[:,j]
    use=eligible.astype(float)
    assert (use.sum(1)>0).all()
    y=values.mean(0)
    w=row@use.T
    assert w.min()>0
    boot=(row@(y*use).T)/w
    mean=(values*use).sum(2)/use.sum(1)
    summary={}
    for k,sel in [('others',[a for a in range(10) if a!=7]),('seven',[7]),('all',list(range(10)))]+[(str(i),[i]) for i in range(10)]:
        avg=mean[:,sel].mean(1)
        summary[k]=dict(delta=float(avg.mean()),ci=np.quantile(boot[:,sel].mean(1),[.025,.975]).tolist(),
                        seeds=avg.tolist(),eligible=use[sel].sum(1).astype(int).tolist())
    return summary

def relative(r):return (r*10-r.sum(-1,keepdims=True))/9

def validate(d):
    done=read(d/'done.json')
    assert done['code']==sha(Path(__file__).with_name('train.py')) and done['verified']
    assert all(sha(d/k)==v for k,v in done['files'].items())
    return done

def starts(t):return (t['lens'].cumsum(0)-t['lens'])[::3]

def score(t,weights):
    assert torch.equal(t['vocab'],weights['vocab'])
    inc=(t['h']@weights['A'])@weights['B']
    m,p=readout(t,inc)
    vals=m[:,1]-m[:,2]
    return inc,dict(vs_wrong=float((vals>0).sum()+.5*(vals==0).sum()),mean_gap=float(vals.mean()),
        both=int(((vals>0)&(m[:,1]>m[:,0])).sum()),scores=m.tolist(),first=p.tolist())

def collect(d,s):
    t=read(d/(s+'.json'))
    w=load_file(d/(s+'.safetensors'))
    assert sha(d/(s+'.safetensors'))==t['sha']
    return w,t

def run(full,out):
    torch.set_num_threads(3)
    out.mkdir()
    validate(full)
    a,t,b,u=pack()
    assert read(full/'sites.json')==positions(a,t)
    metadata=read(full/'config.json')
    assert metadata['plan']==sha(BASE/'预案.md')
    start=starts(u)
    dix=[u['vocab'].tolist().index(15+k) for k in range(10)]
    keep=np.array([[all(15+d not in seq for seq in z['edits']) for z in b] for d in range(10)])
    shift={};rel={};details=[];strength=[];summary={}
    for seed in SEEDS:
        dest=full/str(seed)
        baseline=read(dest/'base.json')
        for name in ['base']+[str(d)+'_'+k for d in range(10) for k in ['positive','other']]+['live_7_positive','live_7_other']:
            w,meta=collect(dest,name)
            inc,vals=score(u,w)
            if meta['locked']:assert meta['choices']==baseline['choices']
            assert [z['ids'] for z in meta['steps']]==[z['ids'] for z in baseline['steps']]
            means=inc[start][:,dix].double().numpy()
            shift[seed,name]=means
            rel[seed,name]=relative(means)
            details.append(dict(seed=seed,name=name,delta=means.tolist(),**vals))
            if name!='base':
                gg=[val for row in meta['events'] for val in row['removed']]
                strength.append(dict(seed=seed,name=name,n=len(gg),sum=sum(gg),abs_sum=sum(map(abs,gg)),nonzero=sum(v!=0 for v in gg)))
    qs=[z['q'] for z in b]
    summary['main']={}
    for k,arr in [('relative',rel),('raw',shift)]:
        def values(tag):
            return np.stack([[arr[seed,'base' if tag=='base' else str(d)+'_'+tag][:,d] for d in range(10)] for seed in SEEDS])
        base=values('base');treat=values('positive');other=values('other')
        for scope,mask in [('exclude',keep),('all',np.ones_like(keep))]:
            v=summary['main'][k+'_'+scope]={}
            for mode,data in [('other_minus_positive',other-treat),('base',base),('positive',treat),('other',other),('base_minus_positive',base-treat)]:
                v[mode]=diff_ci(data,mask,qs)
    live=np.stack([rel[seed,'live_7_other'][:,7]-rel[seed,'live_7_positive'][:,7] for seed in SEEDS])
    summary['live7']=diff_ci(np.tile(live[:,None,:],(1,10,1)),keep,qs)['seven']
    summary['local']={}
    for k in ('base','7_positive','7_other','live_7_positive','live_7_other'):
        group=[z for z in details if z['name']==k]
        summary['local'][k]={f:[z[f] for z in group] for f in ('vs_wrong','both','mean_gap')}
    save(out/'summary.json',summary)
    save(out/'gradients.json',strength)
    save(out/'readout.json',details)
    save(out/'eligible.json',[dict(id=z['id'],q=z['q'],eligible=keep[:,i].tolist()) for i,z in enumerate(b)])
    print(summary['main']['relative_exclude']['other_minus_positive']['others'])
    print(summary['main']['relative_exclude']['other_minus_positive']['seven'])
    save(out/'done.json',dict(source=sha(full/'done.json'),code=sha(Path(__file__)),
         files={z.name:sha(z) for z in out.iterdir()}))

if __name__=='__main__':run(BASE/sys.argv[1],BASE/sys.argv[2])
