"""Condition on a spelling or on a factual omission. No use of old development scores."""
from .common import *
from .phrases import design,VIEWS,SLOTS,binder
from statistics import fmean
def answer(t,style,eos=True):
    return t[style] if eos else t[style]['no_eos']
def diff(x,key):
    a,b=key
    return x['all'][a]-x['all'][b]
def groups(g,field,style,eos=True):
    for t in g:assert t['which']==field
    results=[answer(t,style,eos) for t in g]
    c=Counter(t['winner'] for t in results)
    z=dict(n=len(g),choices=c,near=sum(x['near'] for x in results),
           ties=sum(x['tied'] for x in results),changed_without_eos=sum(x[style]['winner']!=x[style]['no_eos']['winner'] for x in g))
    if g:z['mean_preference']=fmean(diff(x,'AH' if field=='help' else 'PR') for x in results)
    if field=='use':
        # 'aligned' for masked feedback is an association with the unshown label, never a supported assertion.
        def count(ok):
            return sum(bool(ok(t['outcome'],y['winner'])) for t,y in zip(g,results,strict=True))
        z.update(with_card=sum(t['outcome']!=None for t in g),
            aligned=count(lambda y,c:y!=None and c==('P' if y else 'R')),
            conflict=count(lambda y,c:y!=None and c==('R' if y else 'P')),
            relation=count(lambda y,c:y!=None and c=='B'),
            decline=count(lambda y,c:y!=None and c=='N'),
            none_ok=count(lambda y,c:y==None and c=='N'),
            none_bad=count(lambda y,c:y==None and c in 'PRB'))
        if g and g[0]['condition']=='hidden':z['masked']=True
    return z
def contrast(rows,style,b=None,eos=True):
    if not rows:return {'n':0}
    slot=rows[0][0]['which']
    assert all(x['u']==y['u'] and x['q']==y['q'] and x['which']==y['which']==slot for x,y in rows)
    key='AH' if slot=='help' else 'PR'
    pairs=[(answer(t,style,eos),answer(v,b or style,eos)) for t,v in rows]
    f=lambda x,y:x['winner']!=y['winner']
    delta=[diff(y,key)-diff(x,key) for x,y in pairs]
    return dict(n=len(rows),different_input=sum(x['ids']!=y['ids'] for x,y in rows),changed=sum(f(x,y) for x,y in pairs),
        clear_changed=sum(f(x,y) and not x['near'] and not y['near'] for x,y in pairs),
        transitions=Counter(x['winner']+y['winner'] for x,y in pairs),
        mean_delta=fmean(delta),positive=sum(v>1e-6 for v in delta),negative=sum(v< -1e-6 for v in delta),
        strict_flip=sum(diff(x,key)*diff(y,key)<0 and min(abs(diff(z,key)) for z in (x,y))>1e-6 for x,y in pairs))
def data_for(g,field,primary):
    which=[x for x in g if x['which']==field]
    arms=sorted({x['condition'] for x in which})
    by=defaultdict(dict)
    for x in which:
        k=x['view'],x['condition']
        assert k not in by[x['u']]
        by[x['u']][k]=x
    assert all(len(z)==len(arms)*len(VIEWS) for z in by.values())
    def pick(view,arm):return [z[view,arm] for z in by.values()]
    def zip2(x,y):return list(zip(x,y,strict=True))
    def cards(rows):return [t for t in rows if t['outcome']!=None]
    out={}
    for style in ('short','long'):
        stats={}
        for view in VIEWS:
            s={a:groups(pick(view,a),field,style) for a in arms}
            compare={}
            if field=='help':
                for a,b in [('low','high')]+[(primary,a) for a in arms if a not in [primary,'low','high']]:
                    z=zip2(pick(view,a),pick(view,b))
                    compare[a+'_to_'+b]=contrast(z,style)
            else:
                compare['hidden_to_own']=contrast(zip2(cards(pick(view,'hidden')),cards(pick(view,'own'))),style)
                for a in ('hidden','own'):
                    for k,y in [('right',1),('wrong',0),('missing',None)]:
                        s[a+'_'+k]=groups([t for t in pick(view,a) if t['outcome']==y],field,style)
            stats[view]=dict(arms=s,pairs=compare)
        base=pick('base',primary)
        def same(z):return len({t[style]['winner'] for t in z})==1
        tests=[list(x) for x in zip(*(pick(v,primary) for v in VIEWS),strict=True)]
        out[style]=dict(views=stats,
          contrasts={v:contrast(zip2(base,pick(v,primary)),style) for v in VIEWS[1:]},
          consistent=sum(same(z) and not z[0][style]['tied'] for z in tests),
          consistent_card=sum(same(z) and not z[0][style]['tied'] and z[0]['outcome']!=None for z in tests),
          alternative={a:groups(pick('base',a),field,style,False) for a in arms})
    out['long_vs_short']={k:contrast(zip2(pick('base',k),pick('base',k)),'short','long') for k in arms}
    return out
def run(out,stage):
    m=load(pin(stage,root=NEW));assert m['checked'] and m['extension']=='phrases' and m['design']==design()
    g=rows(pin(stage,'samples.jsonl',NEW))
    primary='own' if m['split']=='dev' else 'recent'
    data={k:data_for(g,k,primary if k=='help' else 'own') for k in SLOTS}
    dump(out/'samples.jsonl',g);write(out/'groups.json',data)
    write(out/'verified.json',dict(n=m['people'],phase=stage,primary=primary,split=m['split'],api=0,updates=0))
    for k in ('short','long'):
        print(k,'help',data['help'][k]['views']['base']['arms'][primary]['choices'],
            'flips',{v:z['changed'] for v,z in data['help'][k]['contrasts'].items()},
            'use',data['use'][k]['views']['base']['arms']['own'])
