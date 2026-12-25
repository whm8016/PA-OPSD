"""Relate observable supervision to selected facts and literal prompt instructions on the 128 training rows."""
from collections import Counter
from pathlib import Path
import re,sys,statistics
import numpy as np
from . import R,SRC,read,rows,sha,lines,dump,fixture,card,qid
from .adapt import E
from .probe import span
from .targets import guides
from ..tutor_harness20.design import tokenizer
from .compare import contrast

def signal(g,window):
    start,end=window['start'],window['end']
    v=np.asarray(g,float)
    assert 0<=start<end<=len(v) and np.isfinite(v).all() and v.min()>=0
    r=v[start:end]
    assert len(r)==window['n']
    return dict(begin=start+1,length=len(r),head=start<8,positive=int(sum(r>0)),mean=float(r.mean()),
                norm_sum=float(r.sum()),total=float(v.sum()))

def ref(t,y):
    cited=t['citations']
    if not cited:return None
    assert len(cited)==1
    what=cited[0].splitlines()[0]
    assert t['content'].count(what)==1
    lo=t['content'].index(what)
    return span(y['gold'][:-1],t['content'],lo,lo+len(what))

def review():
    files=('boundaries','conditions')
    assert read(E/'locked.json')['boundaries']==sha(E/'boundaries.jsonl')
    assert read(E/'setup.json')['choices']==sha(E/'conditions.jsonl')
    task=R/'clean_fit01'
    tr=task/'result/rollouts.jsonl'
    assert read(task/'returned.json')['files']['result/rollouts.jsonl']==sha(tr)
    T=R/'targets'
    assert sha(T/'review.jsonl')==read(T/'clean.json')['full_review']
    assert sha(T/'matches.jsonl')==read(T/'matches.json')['picks']
    data=[]
    for k,(x,t,link,w,d,y) in enumerate(zip(fixture('clean'),rows(T/'review.jsonl'),rows(T/'matches.jsonl'),
            *(rows(E/(p+'.jsonl')) for p in files),rows(tr),strict=True),1):
        assert k==w['i']==link['i']==t['i']==d['i'] and len({p['id'] for p in (x,t,link,w,d,y)})==1
        assert t['content']==x['content']==tokenizer().decode(y['gold'][:-1])
        rule=d['prompts']['clean'][-1]['content'].rsplit('历史事实只以学情记录为准。',1)[1].split('保留清楚的数学解释')[0]
        assert rule in d['prompts']['math'][-1]['content'] and rule in d['prompts']['state'][-1]['content']
        allowed=re.findall(r'\[(\d+)\]',rule)
        public={h.splitlines()[0][1:-1]:h.endswith('正确') for h in card(x)['可引用历史']}
        assert set(allowed)=={a for a,v in public.items() if v}
        assert bool(allowed)==('从中选' in rule) and bool(allowed)!=('禁止称赞' in rule)
        sel=link['selected']
        new=sel['old'] if sel else None
        cited=ref(t,y)
        used=cited['fragment'][1:-1] if cited else None
        if new:assert public[new]==sel['success']
        mode='成功' if used and public[used] else '错误' if used else '未标号'
        compat=bool(used in allowed) if allowed else used is None
        # An optional link never demands a citation. Mismatch only describes explicit labels.
        alt=(used is None or used==new)
        data.append(dict(i=k,q=qid(x),require_history=bool(allowed),original_choices=allowed,chosen=new,ce_old=used,
            ce_mode=mode,old_agrees=compat,new_agrees=alt,condition=d['situation'],risk=w['risk'],
            bad=signal(y['kl_gradient'],w['bad']) if w['bad'] else None,
            ref=signal(y['ce_gradient'],cited) if cited else None,question=signal(y['ce_gradient'],w['good'])))
    assert len(data)==128 and sum(t['require_history'] for t in data)==127
    return data

def group(ls):
    out=dict(n=len(ls),groups=len(set(x['q'] for x in ls)),errors=dict(Counter(x['risk'] for x in ls)))
    for tag in ['bad','ref','question']:
        v=[x[tag] for x in ls if x[tag]]
        if not v:continue
        starts=[t['begin'] for t in v]
        out[tag]=dict(n=len(v),min=min(starts),max=max(starts),median=statistics.median(starts),
            first_8=sum(t['head'] for t in v),tokens=sum(t['length'] for t in v),nonzero=sum(t['positive'] for t in v),
            mean_direct=float(np.mean([t['mean'] for t in v])),within_norm_fraction=float(np.mean([t['norm_sum']/t['total'] for t in v])))
    return out

def tabulate(ls):
    panels={'all':ls}
    for key in ['risk','ce_mode','condition','old_agrees','new_agrees']:
        for t in ls:
            panels.setdefault(key+'_'+str(t[key]),[]).append(t)
    return panels

def tally(a,b,ls):
    return dict(Counter(f"{t[a]} / {t[b]}" for t in ls))

def main(folder):
    dest=R/folder;dest.mkdir()
    ls=review()
    lines(dest/'where.jsonl',ls)
    obj=dict(gradients={k:group(v) for k,v in tabulate(ls).items()},rules=tally('require_history','ce_mode',ls),
            chosen=tally('condition','ce_mode',ls),agreements=tally('old_agrees','new_agrees',ls),
            binding=sha(E/'locked.json'),source=sha(R/'clean_fit01/verified.json'),marks=sha(dest/'where.jsonl'),
            code=sha(SRC/'alignment.py'))
    dump(dest/'summary.json',obj)
    print(obj['gradients']['all'],obj['rules'],obj['chosen'],obj['agreements'])

def follow(where,probe,summary,folder):
    """Contrast real prefix readouts. Deltas are not empirical parameter gradients."""
    stat=R/where/'summary.json'
    pos=R/where/'where.jsonl'
    assert sha(pos)==read(stat)['marks'] and read(stat)['binding']==sha(E/'locked.json')
    src=R/probe/'result/measurements.jsonl'
    sm=R/summary/'stats.json'
    assert read(sm)['verified']==sha(R/probe/'verified.json') and sha(src)==read(R/probe/'verified.json')['sha']
    dest=R/folder;dest.mkdir()
    ls=rows(pos)
    for x,y,w in zip(ls,rows(src),rows(E/'boundaries.jsonl'),strict=True):
        assert x['i']==y['i']==w['i'] and y['id']==w['id']
        for arm,u in y['conditions'].items():
            x[arm]={}
            for key in ['bad','ref','question']:
                b=x[key]
                if not b:continue
                side='sample' if key=='bad' else 'target'
                g=np.asarray(u[side]['lp'])
                chosen=slice(b['begin']-1,b['begin']-1+b['length'])
                a=g[chosen]
                x[arm][key]=float(a.mean())
                if side=='sample':
                    # For a fixed student, FKL is weighted by 1/2, batch size 4.
                    wt=np.ones(len(g))
                    wt[:8]=3
                    wt=wt[chosen]/(8*wt.sum())
                    x[arm]['pressure']=float((np.exp(a)*wt).mean())
    fields=['bad','pressure','ref','question']
    pairs=[('state','math'),('state','shuffled'),('checked','state'),('evolve','state'),('evolve','general')]
    panels={}
    for name,sub in tabulate(ls).items():
        data={}
        for k in fields:
            f=[x for x in sub if k in x['clean']]
            if not f:continue
            for a,b in pairs:
                if len(set(x['q'] for x in f))<2:continue
                qa,qb=map(lambda t:np.asarray([x[t][k] for x in f]),(a,b))
                data.setdefault(a+'-'+b,{})[k]=contrast(qa,qb,[x['q'] for x in f])
        panels[name]=data
    for k in ('evolve-state','evolve-general'):
        assert abs(panels['all'][k]['bad']['mean']-read(sm)['panel']['all']['pairs'][k]['fault']['mean'])<1e-12
    lines(dest/'signals.jsonl',ls)
    dump(dest/'summary.json',dict(panels=panels,signals=sha(dest/'signals.jsonl'),program=sha(SRC/'alignment.py'),
                                    probe=sha(sm),training=sha(stat)))
    print(panels['all']['evolve-state'])
if __name__=='__main__':
    cmd,*args=sys.argv[1:]
    assert all(k.replace('_','').isalnum() for k in args)
    {'train':main,'probe':follow}[cmd](*args)
