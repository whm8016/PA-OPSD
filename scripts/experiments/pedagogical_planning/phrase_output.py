"""Freeze purpose, start, and follow-up while passing the selected help to the same writer."""
from .common import *
from .phrases import group,binder,design,SLOTS,VIEWS
from . import fresh
from .step_writer import Writer
from .release_binding import LATEST
from .events import key,bank
from .binding import fence
def assemble(t,writer,h,r):
    a=key(t);o=binder().offer(*a)
    assert len(o.cards)<=1
    if h not in ['A','H','U','?'] or r not in ['P','R','B','N','?']:raise ValueError('syntax')
    chosen=h if h!='?' else 'U';purpose=r if r!='?' else 'N'
    slot=o.cards[0][0] if o.cards and purpose!='N' else 'X'
    plan=chosen+'C'+slot+purpose+'F'
    link=binder().bind(*a,'own',o.tag,plan)
    if link['i']!=None:
        assert link['status']=='accepted'
        info=fresh.package()[1].resolve(*a,link['i'],'same_condition_role',version=LATEST)
        y=info['correct']
        assert purpose in ['B','P' if y else 'R']
        assert info['t']<o.identity[2]
        assert info['t'].replace('T',' ') in link['fact'] and '['+info['q']+']' in link['fact']
    else:assert link['bridge']==link['fact']==''
    literal=link['fact'] if purpose in 'PR' else ''
    connection=link['bridge']
    draft=writer.write(*a,plan)
    assert draft['reason']==('clarification' if chosen=='U' else 'verified_form')
    body=draft['text'];screen=fence(body,True)
    spoken=literal+connection+body
    # A separate conservative option. A relation can give away the first step before a question.
    safe=(literal if chosen!='U' else '')+(connection if chosen=='H' else '')+body
    return dict(plan=plan,help=h,use=r,fallback=(h=='?' or r=='?'),gate=link['status'],event=link['i'],fact=literal,bridge=connection,
                text=body,screen=screen,raw=spoken,shown=spoken if screen=='keep' else None,
                conservative=safe if screen=='keep' else None,preempt=bool(connection and chosen!='H'))
def changes(pairs):
    return {k:sum(x[k]!=y[k] for x,y in pairs) for k in ('help','use','raw','shown','conservative','screen','text','fact','bridge','preempt')}
def summarize(g):
    return dict(n=len(g),help=Counter(x['help'] for x in g),use=Counter(x['use'] for x in g),status=Counter(x['gate'] for x in g),
        shown=sum(x['shown'] is not None for x in g),preempt=sum(x['preempt'] for x in g),
        explicit=sum(bool(x['fact']) for x in g),explicit_shown=sum(bool(x['fact'] and x['shown']) for x in g),
        fallback=sum(x['fallback'] for x in g),screen=Counter(x['screen'] for x in g))
def run(out,report,library):
    cp=load(pin(report,root=NEW));stage=cp['phase']
    spec=load(pin(stage,root=NEW));assert spec['design']==design() and spec['checked']
    split=spec['split'];primary=cp['primary'];ppl=group(split,spec['gate'])
    ver=load(pin(spec['gate'],root=NEW));assert ver['library']==library
    permitted={r['item'] for r in rows(pin(library,'reviewed.jsonl',NEW))}
    w=Writer(fresh.package()[1],permitted,version=LATEST)
    idx={(x['u'],x['which'],x['view'],x['condition']):x for x in rows(pin(stage,'samples.jsonl',NEW))}
    assert len(idx)==spec['n']
    people={};result=[];examples=[]
    for t in ppl:
        u=t['u'];d=people[u]={};own=binder().offer(*key(t),'own')
        assert len(own.cards)<=1
        def item(slot,view,condition):
            x=idx[u,slot,view,condition]
            assert x['q']==t['q'] and x['receipt']==binder().offer(*key(t),'none' if condition=='none' else 'own').tag
            return x
        refer=item('use','base','own')
        assert (own.cards[0][1].correct if own.cards else None)==refer['outcome']
        ref=refer['long']['winner']
        for style in ('short','long'):
            for arm in (['total','recent','high','low','own','other'] if split=='dev' else ['total','recent','high','low']):
                q=item('help','base',arm)
                c=q[style]['winner']
                z=assemble(t,w,c,ref)
                d[(style,arm)]=z
                result.append(dict(u=u,q=t['q'],image=t['image'],split=split,arm=arm,style=style,detail=q['detail'],
                    real_card=refer['outcome'],use_style='long',**z))
        both=assemble(t,w,item('help','base',primary)['short']['winner'],refer['short']['winner'])
        a=d['long',primary];b=d['short',primary]
        cases=dict(short_both=both,short_help=b,long_both=a)
        outcomes={}
        for field in SLOTS:
            table={}
            for v in VIEWS:
                for c in (['own','none','hidden'] if field=='use' else sorted({j for i,j in d})):
                    x=item(field,v,c)
                    table[v+'_'+c]={k:{w1:x[k][w1] for w1 in ('winner','margin','letters','near')} for k in ['short','long']}
                    table[v+'_'+c]['detail']=x['detail']
            outcomes[field]=table
        ex=dict(u=u,q=t['q'],question=bank()[t['q']]['body'],image=t['image'],split=split,
            primary=primary,outcome=refer['outcome'],record=vars(own.cards[0][1]) if own.cards else None,
            setups=cases,results=outcomes)
        examples.append(ex)
    paired={}
    for style in ['short','long']:
        sets=sorted(k for i,k in next(iter(people.values())) if i==style)
        res={k:summarize([d[style,k] for d in people.values()]) for k in sets}
        deltas={k:changes([(d[style,primary],d[style,k]) for d in people.values()]) for k in sets if k!=primary}
        deltas['high_low']=changes([(d[style,'high'],d[style,'low']) for d in people.values()])
        assert all(v['fact']==v['bridge']==v['use']==0 for v in deltas.values())
        paired[style]=dict(groups=res,deltas=deltas)
    both=[x['setups'] for x in examples]
    paired['short_both']=summarize([x['short_both'] for x in both])
    paired['short_to_long']=changes([(x['short_help'],x['long_both']) for x in both])
    paired['use_short_to_long']=changes([(x['short_both'],x['short_help']) for x in both])
    dump(out/'samples.jsonl',result);dump(out/'examples.jsonl',examples)
    write(out/'groups.json',paired)
    write(out/'verified.json',dict(source=report,n=len(ppl),rows=len(result),split=split,library=library,primary=primary,api=0,updates=0))
    print('full phrases',paired['long']['groups'][primary]);print(paired['short_both'])
