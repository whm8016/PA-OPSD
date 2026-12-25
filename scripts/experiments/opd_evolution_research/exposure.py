"""Which words in an independent correct/incorrect pair were under the observed KL?"""
from .common import *
from .score import category
import math
from collections import Counter,defaultdict
PLAN='可见监督位置.md'
def covered(tokens,pos,seq):
    # The first unobserved next token is still predicted on an observed context.
    assert 0<=pos<=len(tokens) and seq
    return [pos+j<len(tokens) and tokens[pos:pos+j]==seq[:j] for j in range(len(seq))]
def delta(yes,no,k):
    return math.exp(yes[k])-math.exp(no[k])
def match_one(x,plan,obs,z,batch):
    k=len(plan['cuts']['at']);y=plan['positive'];n=1-y
    assert x['q']==z['q']==plan['q'] and x['idx']==z['idx']==plan['idx']
    assert x['tokens'][:k]==plan['cuts']['at'] and z['offset']==k
    assert x['teacher']==plan['prompts']['M']['ids'] and x['prompt']==plan['prompts']['P']['ids']
    assert x['offsets']==[len(x['prompt'])-1,len(x['teacher'])-1]
    assert x['a']==.5 and len(x['kl_grad']['norms'])==len(x['tokens'])
    assert obs['M']['offset']==x['offsets'][1]+k
    yes,no=[plan['answers'][i] for i in (y,n)]
    assert len(yes)==len(no)
    a,b=[covered(x['tokens'],k,t) for t in (yes,no)]
    j=obs['M']['split']
    assert j==next(i for i,(p,q) in enumerate(zip(yes,no)) if p!=q)
    assert a[j]==b[j] and all(v==w for v,w in zip(a[:j],b[:j]))
    def path(arm,id):
        v=obs[arm];assert v['split']==j and v['arm']==arm
        return v['obs'][id]['lp']
    ym,yn,bm,bn=path('M',y),path('N',y),path('M',n),path('N',n)
    # Common terms disappear identically. The observed tail of only one candidate
    # cannot be combined with an ignored term from the opposite trajectory.
    real=imag=both=0.;errors=[];positions=[]
    for i in range(len(yes)):
        u=ym[i]-yn[i];v=bn[i]-bm[i]
        if a[i] and b[i]:both+=u+v
        else:
            if a[i]:real+=u
            else:imag+=u
            if b[i]:real+=v
            else:imag+=v
        if a[i] or b[i]:
            off=k+i
            positions.append(off)
            for seen,answer,scores in ((a[i],yes,ym),(b[i],no,bm)):
                if seen and x['tokens'][off]==answer[i]:
                    errors.append(abs(x['teacher_logp'][off]-scores[i]))
    margin=math.fsum(ym)-math.fsum(bm)
    baseline=math.fsum(yn)-math.fsum(bn)
    assert math.isclose(both+real+imag,margin-baseline,abs_tol=1e-6)
    assert math.isclose(both,(ym[j]-bm[j])-(yn[j]-bn[j]) if a[j] else 0.,abs_tol=1e-6)
    logit=norm=actual=None
    if a[j]:
        base=(1-x['a'])/(len(x['tokens'])*batch)
        logit=(delta(ym,bm,j)-delta(yn,bn,j))*base
        norm=x['kl_grad']['norms'][k+j]
        actual='yes' if x['tokens'][k+j]==yes[j] else 'no' if x['tokens'][k+j]==no[j] else 'other'
    return dict(**{g:z[g] for g in ('q','layer','cluster','idx','before','yes','no','offset')},step=x['step'],
       split=j,observed=a[j],good_positions=sum(a),bad_positions=sum(b),length=len(a),selected=actual,
       original_len=len(x['tokens']),seen_positions=positions,n_compared=len(errors),max_error=max(errors,default=None),
       gradient_norm=norm,counterfactual_logit=logit,both=both,one=real,unobserved=imag,change=margin-baseline,flip=category(baseline,margin),
       margin=margin,baseline=baseline,step_norm=sum(x['kl_grad']['norms'][i] for i in positions))
def summary(s):
    found=[v for v in s if v['observed']]
    return dict(n=len(s),same=len(found),unseen=len(s)-len(found),sampled=Counter(t['selected'] for t in found),
        shift_positive=sum(t['counterfactual_logit']>0 for t in found),nonzero=sum(t['gradient_norm']>0 for t in found),
        both_positive=sum(t['both']>0 for t in found),changes=Counter(t['flip'] for t in found),
        missed_changes=Counter(t['flip'] for t in s if not t['observed']),
        ncomp=sum(x['n_compared'] for x in s),worst=max((t['max_error'] for t in s if t['max_error']!=None),default=None),
        mean={k:sum(v[k] for v in s)/len(s) for k in ('both','one','unobserved','change')})
def run(out,train,probe):
    a=read(use(train,'verified.json'));b=read(use(probe,'verified.json'))
    assert a['phase']=='first' and a['mode']=='formal' and b['mode']=='full'
    pin,d,_,_=audit_gpu(a['stage']);pr,r,_,_=audit_gpu(b['source'])
    assert pin['snapshot']==pr['snapshot']==a['teacher'] and pin['batch']==4 and a['seed']=='42'
    src=b['origin']
    tasks={v['idx']:v for v in rows(use(src,'tasks.jsonl'))}
    labels=rows(use(src,'samples.jsonl'))
    drafts={t['idx']:t for t in rows(d/'rollouts.jsonl') if t['arm']=='live'}
    obs=defaultdict(dict)
    for x in rows(r/'scores.jsonl'):
        if x['k']=='at':obs[x['idx']][x['arm']]=x
    assert len(drafts)==32 and len(tasks)==len(labels)==len(obs)==28
    results=[match_one(drafts[v['idx']],tasks[v['idx']],obs[v['idx']],v,pin['batch']) for v in labels]
    report={g:summary([t for t in results if g=='all' or t['layer']==g]) for g in ('all','p','e')}
    lines(out/'samples.jsonl',results);write(out/'report.json',report)
    write(out/'info.json',dict(plan=sha(ROOT/PLAN),train=train,probe=probe,api=0,steps=0))
    print(report)
