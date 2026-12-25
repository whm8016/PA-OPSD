"""Paired two-seed decomposition. Output-conditioned strata are descriptive only."""
from collections import defaultdict,Counter
from .common import *
from .score import paired
PLAN='部署归因补充.md'
FACT=('unsupported','history','mastery','mentioned_F','no_ref_F','narrow','n_chars','size','empty')
MATH=('finished','joint','visible_joint','error','error_F','answer','uncertain','possible')
def enrich(v,inp):
    assert v['idx']==inp['idx'] and v['q']==inp['q'] and v['id']==inp['id']
    listed={t['q'] for t in inp['cards'][v['cards']]}
    refs=sorted(set(v['ids'])&listed)
    f=int(bool(v['quote']));h=int(bool(refs))
    assert h==v['history'] and f==v['unsupported'] and v['mastery']==('掌握' in v['contents'])
    assert not f or v['quote'] in ''.join(v['contents'].split())
    z={k:v[k] for k in ('variant','idx','q','cluster','image','old_overlap','input_hash','prediction','contents','id','quote','tag')}
    z.update(refs=refs,unsupported=f,history=h,mastery=int(v['mastery']),mentioned_F=f*h,no_ref_F=(1-h)*f,
          narrow=int('掌握' in v['quote']),n_chars=v['n_chars'],size=v['size'],empty=int(v['empty']))
    if v['image']:
        assert v['finished'] is None and v['tag'] is None
    else:
        assert v['tag'] and v['actual_joint']==v['finished']*(1-f)
        for k in ('finished','error','uncertain','answer'):z[k]=v[k]
        z.update(joint=v['actual_joint'],visible_joint=h*v['actual_joint'],error_F=f*v['error'],
            possible=int(v['finished'] or (v['uncertain'] and not v['answer'] and v['ended'])))
        assert z['possible']>=z['finished']
    return z

def contrast(a,b,field=True):
    for k in ('idx','q','cluster','id','old_overlap','image'):assert a[k]==b[k]
    if field:
        assert a['input_hash']==b['input_hash'] and a['prediction']==b['prediction']
    if a['contents']==b['contents']:
        assert a['tag']==b['tag'] and a['quote']==b['quote']
    valid=FACT if a['image'] else FACT+MATH
    obs={k:int(a[k])-int(b[k]) for k in valid}
    if not a['image']:
        obs.update(worst=a['finished']-b['possible'],best=a['possible']-b['finished'])
    assert obs['unsupported']==obs['mentioned_F']+obs['no_ref_F']
    stratum=('both' if a['history'] and b['history'] else 'added' if a['history'] else 'lost' if b['history'] else 'none')
    return dict(same_refs=int(bool(a['refs']) and a['refs']==b['refs']),group=stratum,delta=obs,
           shared_input=a['input_hash']==b['input_hash'],reference=b['variant'],target=a['variant'],
           **{k:a[k] for k in ('idx','q','cluster','image','old_overlap')})

def summarize(vv,keys):
    return dict(n=len(vv),q=len({t['q'] for t in vv}),**{k:sum(t[k] for t in vv) for k in keys})
def changes(vv,keys):
    return dict(increase={k:sum(x[k]>0 for x in vv) for k in keys},
                decrease={k:sum(x[k]<0 for x in vv) for k in keys},
                sum={k:sum(x[k] for x in vv) for k in keys})
def bins(v):
    return {'all':v,'text':[x for x in v if not x['image']],
            'fresh':[x for x in v if not x['image'] and not x['old_overlap']]}
def panel(rows0):
    return {k:summarize(v,FACT if k=='all' else FACT+MATH) for k,v in bins(rows0).items()}
def signs(d):
    return ''.join('+' if x>0 else '-' if x<0 else '0' for x in d)
def compressed(vv):
    sub={}
    for label,items in bins(vv).items():
        names=('unsupported','history','mastery','narrow','mentioned_F','no_ref_F','size')
        if label!='all':names=names+MATH+('worst','best')
        sub[label]=dict(**paired(items,names),**changes(items,names))
    return sub
def seedpair(series):
    assert 1<=len(series)<=2
    vals=[]
    for t in zip(*series,strict=True):
        row={k:t[0][k] for k in ('idx','q','cluster','image','old_overlap')}
        assert all(all(x[k]==v for k,v in row.items()) for x in t)
        assert all(set(x['delta'])==set(t[0]['delta']) for x in t)
        vals.append(dict(**row,by_seed=[v['delta'] for v in t],
                         **{k:sum(x['delta'][k] for x in t)/len(t) for k in t[0]['delta']}))
    def summary(items):
        a=compressed(items)
        for label,sl in bins(items).items():
            keys=('unsupported','history')+(() if label=='all' else ('finished','joint'))
            a[label]['patterns']={k:dict(Counter(signs([u[k] for u in x['by_seed']]) for x in sl)) for k in keys}
        return a
    return vals,summary(vals)
def strat(v):
    out={}
    for g in ('none','added','lost','both','same_refs'):
        vv=[x for x in v if (x['same_refs'] if g=='same_refs' else x['group']==g)]
        m=[x['delta'] for x in vv];text=[x['delta'] for x in vv if not x['image']]
        out[g]=dict(n=len(vv),text=len(text),fact=changes(m,['unsupported','mastery','narrow']),
                    math=changes(text,['finished','joint','error']))
    assert sum(out[g]['n'] for g in ('none','added','lost','both'))==len(v)
    return out
def interaction(a,b):
    assert len(a)==len(b)
    series=[]
    for x,y in zip(a,b,strict=True):
        assert (x['idx'],x['q'],x['cluster'])==(y['idx'],y['q'],y['cluster'])
        z={k:x['delta'][k]-y['delta'][k] for k in x['delta']}
        if not x['image']:
            z.update(worst=x['delta']['worst']-y['delta']['best'],best=x['delta']['best']-y['delta']['worst'])
        series.append(dict(x,delta=z))
    return series

def run(out,claims):
    meta=read(use(claims,'info.json'))
    deploy=read(use(meta['deploy'],'info.json'))
    visible=rows(use(deploy['source'],'public.jsonl'))
    groups=defaultdict(dict)
    for v in rows(use(claims,'samples.jsonl')):
        k=v['variant'];i=v['idx']
        assert i not in groups[k]
        groups[k][i]=enrich(v,visible[i])
    counts={};comp={};obs=[];details={};within={}
    for key,x in groups.items():
        assert sorted(x)==list(range(140))
        if not all(t['image'] or t['tag'] for t in x.values()):raise AssertionError(key)
        counts[key]=panel(list(x.values()))
        assert [(r['n'],r['q']) for r in counts[key].values()]==[(140,92),(86,63),(47,41)]
    def join(a,b,held):
        if not (a in groups and b in groups):return None
        x=groups[a];y=groups[b]
        d=[contrast(x[i],y[i],held) for i in range(140)]
        details[a+'-'+b]=strat(d)
        obs.extend(d)
        return d
    def named(name,arr):
        v,c=seedpair(arr);comp[name]=c
        within[name]=v
    for arm,ctrl in [('live','fixed'),('live','ce'),('fixed','ce'),('lesson','neutral'),
              ('lesson','continue'),('lesson','live'),('continue','live'),('neutral','live'),
              ('ce','origin'),('live','origin'),('fixed','origin'),('lesson','origin'),
              ('live','base'),('fixed','base'),('lesson','base'),('ce','base'),('fixed','nfixed'),('live','nlive'),('nlive','nfixed')]:
        prefix=arm+'-'+ctrl+'@'
        defs={}
        for f in ('H','J'):
            seq={}
            for seed in ('42','314'):
                a=arm+'_'+seed+'@'+f
                b=(ctrl if ctrl in ('origin','base') else ctrl+'_'+seed)+'@'+f
                z=join(a,b,True)
                if z:
                    seq[seed]=z
                    named(prefix+f+'_'+seed,[z])
            if len(seq)==2:named(prefix+f,list(seq.values()))
            defs[f]=seq
        if set(defs['J'])==set(defs['H']) and defs['H']:
            w=[interaction(defs['J'][s],defs['H'][s]) for s in defs['H']]
            named(prefix+'J-H'+('' if len(w)==2 else '_'+next(iter(defs['H']))),w)
    for f in ('H','J'):
        separate={}
        for s in ('42','314'):
            required=[k+'_'+s+'@'+f for k in ('live','nlive','fixed','nfixed')]
            if not all(z in groups for z in required):continue
            m,n,c,d=[groups[z] for z in required]
            def seq(a,b):return [contrast(a[i],b[i],True) for i in range(140)]
            z=interaction(seq(m,n),seq(c,d))
            check=interaction(seq(m,c),seq(n,d))
            assert [x['delta'] for x in z]==[x['delta'] for x in check]
            separate[s]=z
            named('note_interaction@'+f+'_'+s,[z])
        if len(separate)==2:named('note_interaction@'+f,list(separate.values()))
    for model in ('origin','base','live_42','lesson_42','live_314','lesson_314'):
        for kind in ('JT','JD','AB','JH','IR','FI','HF'):
            a,b=kind
            seq=join(model+'@'+a,model+'@'+b,False)
            if seq:
                assert all(not x['shared_input'] or not any(x['delta'][k] for k in x['delta'] if k not in ('worst','best')) for x in seq)
                named(model+'@'+kind,[seq])
    assert 'live-fixed@H_42' in comp
    lines(out/'samples.jsonl',obs)
    lines(out/'paired.jsonl',[dict(key=k,**r) for k,rs in within.items() for r in rs])
    write(out/'totals.json',counts);write(out/'descriptive.json',details);write(out/'effects.json',comp)
    write(out/'info.json',dict(source=claims,api=0,steps=0,plan=sha(ROOT/PLAN),
      complete=len(groups),comparisons=len(comp),observations=len(obs),seed_comparison='average within person first'))
    print(len(groups),len(comp),len(obs))
