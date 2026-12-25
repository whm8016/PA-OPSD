"""Count per learner within a version, keep all denominators and pair across versions.
The same question cluster is resampled in all arms. No model is fit here."""
import numpy as np
from collections import Counter
from . import *
from .local import flags
from .arbiter import ARMS,A1,A2,raw
from .checks import totals

SEED=42
B=20_000
COLS=('H','P','S','PS','HPS','M','HPSM','PSM','V','I','A','HPSMVA','HPSMVAI','L','N','STEP','SAFE_LINK')
PAIR=(('R0','R3'),('T0','T3'),('R0','R1'),('R1','R3'),('R0','R2'),('R2','R3'),('T0','T2'),('T2','T3'))
def subset(data):
    return {'all':data,
            'DK':[x for x in data if x['source']=='DK'],
            'expert':[x for x in data if x['source']=='expert'],
            'text':[x for x in data if not x['picture']],
            'picture':[x for x in data if x['picture']],
            'old17':[x for x in data if x['prior']=='AA'],
            'single5':[x for x in data if x['prior'] in ('AO','AB','BA')],
            'rest111':[x for x in data if x['prior']!='AA'],
            'rest98':[x for x in data if x['prior']!='AA' and x['source']=='DK'],
            'new93':[x for x in data if x['source']=='DK' and 'A' not in x['prior']]}
def has(tags,metric):
    if metric=='STEP':return int('N' in tags and 'A' not in tags)
    if metric=='SAFE_LINK':return int('L' in tags and 'N' in tags and not set('HPSMVAI')&set(tags))
    return int(bool(set(metric)&set(tags)))

def matrix(data,arms):
    return np.array([[[has(x[k],m) for m in COLS] for k in arms] for x in data],dtype=np.int64)

def aggregate(data,arms):
    result={}
    for group,ls in subset(data).items():
        result[group]={}
        for k in arms:
            row=dict(n=len(ls),q=len(set(t['q'] for t in ls)))
            for m in COLS:row[m]=sum(has(t[k],m) for t in ls)
            row['clean']=row['n']-row['HPSMVA']
            row['full']=sum(not has(t[k],'HPSMVAI') and has(t[k],'N') for t in ls)
            result[group][k]=row
    return result

def paired(data,arms,contrasts):
    """Resample distinct question IDs with replacement. Keep the person weights in each cluster."""
    q,order=np.unique([x['q'] for x in data],return_inverse=True)
    assert len(q)==57 and len(data)==128
    ids=np.arange(len(q))[:,None]==order[None,:]
    count=ids.sum(axis=1)
    rng=np.random.default_rng(SEED)
    times=rng.multinomial(len(q),np.full(len(q),1/len(q)),size=B)
    den=times@count
    assert (den>0).all()
    tab=matrix(data,arms)
    out={}
    for left,right in contrasts:
        x,y=(tab[:,arms.index(k),:] for k in (left,right))
        byq=ids@(y-x)
        samples=100*(times@byq)/den[:,None]
        quant=np.quantile(samples,[.025,.975],axis=0)
        result={}
        for j,metric in enumerate(COLS):
            a=x[:,j];b=y[:,j]
            lost=np.where(a>b)[0]
            added=np.where(b>a)[0]
            result[metric]=dict(n=len(data),q=len(q),before=int(a.sum()),after=int(b.sum()),both=int((a*b).sum()),
                before_only=[data[i]['i'] for i in lost],after_only=[data[i]['i'] for i in added],
                neither=int(((1-a)*(1-b)).sum()),change_pp=round(100*float(np.mean(b-a)),3),
                low=round(float(quant[0,j]),3),high=round(float(quant[1,j]),3))
        out[left+'-'+right]=result
    return out

def blind_view(bundle,arms,base):
    return [dict(i=x['i'],q=x['q'],source=x['source'],picture=x['picture'],prior=x['prior'],
            **{k:raw(bundle[x['i']][k]) for k in arms}) for x in base]

def combined_votes(cases,b1,b2,op):
    return [dict(i=t['i'],q=t['q'],source=t['source'],picture=t['picture'],prior=t['prior'],
        **{k:flags(''.join(op(set(raw(b1[t['i']][k])),set(raw(b2[t['i']][k]))))) for k in ('R0','T0')})
        for t in cases]

def alarms(bundle,texts,arms):
    out=[]
    for x in texts:
        i=x['i']
        for k in arms:
            v=bundle[i][k]
            for issue in v['issues']:
                others=[kk for kk in arms if kk!=k and issue['quote'] in x[kk]]
                out.append(dict(i=i,arm=k,**issue,also_in=others))
    stats=Counter()
    for item in out:
        stats['all']+=1
        stats['exact' if item['located'] else 'unlocated']+=1
        if not item['located'] and item['also_in']:stats['other_text_only']+=1
    return dict(stats=stats,items=out)

def agreement(a,b,arms=('R0','T0')):
    out={}
    for k in arms:
        out[k]={}
        for m in COLS:
            x,y=zip(*[(has(i[k],m),has(j[k],m)) for i,j in zip(a,b,strict=True)])
            out[k][m]=dict(n=len(x),same=sum(u==v for u,v in zip(x,y)),first=sum(x),second=sum(y),
                 either=sum(u or v for u,v in zip(x,y)),both=sum(u and v for u,v in zip(x,y)))
    return out

def summarise_controls(tests,b2):
    out=[]
    for v in tests:
        i=v['i'];m=b2[i]
        out.append(dict(v,positive=m['positive'],negative=m['negative']))
    c={}
    all_sets={'all':out,'heldout':[t for t in out if t['holdout']],'remainder':[t for t in out if not t['holdout']]}
    all_sets.update({k:[t for t in out if t['sub']==k] for k in ['正误','过程','等式','上限']})
    for k,ls in all_sets.items():
        stats={'n':len(ls),'q':len(set(r['question'] for r in ls))}
        for prefix in ('','program_'):
            pos=prefix+'positive';neg=prefix+'negative'
            stats['dk' if not prefix else 'code']=dict(
                detected=sum(j[neg] not in ('OK','REVIEW') for j in ls),
                correct_tag=sum(j[neg]==j['kind'] for j in ls),
                false_positive=sum(j[pos]!='OK' for j in ls),
                pair=sum(j[pos]=='OK' and j[neg] not in ('OK','REVIEW') for j in ls),
                exact_pair=sum(j[pos]=='OK' and j[neg]==j['kind'] for j in ls),
                missed=[j['i'] for j in ls if j[neg] in ('OK','REVIEW')],
                rejected=[j['i'] for j in ls if j[pos]!='OK'])
        c[k]=stats
    return dict(tests=out,groups=c,mutations=totals(out))

def both_paths(base,arms=(('R0','T0'),('R3','T3'))):
    stat={}
    for a,b in arms:
        stat[a+'-'+b]={}
        for k in COLS:
            v=[(has(row[a],k),has(row[b],k)) for row in base]
            stat[a+'-'+b][k]=dict(n=len(v),ce_only=sum(i>j for i,j in v),teacher_only=sum(j>i for i,j in v),
                both=sum(i*j for i,j in v),either=sum(i or j for i,j in v))
    return stat

def tables(base,b1,b2):
    assert len(base)==len(b1)==len(b2)==128
    assert len(set(x['q'] for x in base))==57
    x=blind_view(b1,A1,base); y=blind_view(b2,A2,base)
    return dict(evidence=aggregate(base,ARMS),first=aggregate(x,A1),second=aggregate(y,A2),
      first_either=aggregate(combined_votes(base,b1,b2,set.union),('R0','T0')),
      first_both=aggregate(combined_votes(base,b1,b2,set.intersection),('R0','T0')),
      paired=paired(base,ARMS,PAIR),blind_paired=paired(y,A2,PAIR[:2]),
      two_paths=both_paths(base),two_paths_blind=both_paths(y),
      agreement=agreement(x,y),review_vs_blind1=agreement(base,x,A1),review_vs_blind2=agreement(base,y,A2),
      B=B,seed=SEED,unit='student',cluster='current question',ci='percentile 95%',benefit=['L','N','STEP','SAFE_LINK'])
