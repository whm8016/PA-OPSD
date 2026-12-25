"""End-to-end read-only bridge. Never append anything to an existing model reply."""
from .common import *
from . import release_join as first
from .deploy import audited
from collections import defaultdict,Counter
import sys,importlib.util
PLAN='新接口隔离约定.md'
SECOND=BASE/'pedagogical_planning/decision_20261218_r1/package02'
BIND='52aa98485f9b2c1346ef5c1c67aaa829809970d2bbdc178763d88adf63df44a8'

def launch():
    folder=SECOND/'delivery'
    assert sha(SECOND/'verified.json')=='4a357e9337f46b3158741a50da143333452a3482b0b4d1aed7690c4eb89bb930'
    ok=read(SECOND/'verified.json');man=read(folder/'manifest.json')
    assert ok['release']==man['release']==first.SEAL and ok['sha']==BIND==sha(folder/'manifest.json')
    assert ok['files']==man['files'] and all(sha(folder/k)==v for k,v in ok['files'].items())
    assert sha(first.external('lock01','bank.jsonl'))=='4425267e06086a56e5cf910bb827bd6c8df491696d877e4fa722eb28fa2f66d1'
    lib,db=first.opened()
    assert man['version']==lib.VERSION=='lt-state-20261218.2'
    pkg=folder/'longtutor_planning'
    spec=importlib.util.spec_from_file_location('_frozen_planning_02',pkg/'__init__.py',submodule_search_locations=[str(pkg.resolve())])
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    h=mod.Harness(first.PACKAGE/'handoff03/release')
    items=read(pkg/'reviewed.json')
    assert len(items)==man['items']==20
    return h,lib,db,set(items)

def history(x,ev,ys):
    h=[]
    for i in range((x['u']-1)*199,x['u']*199):
        e,y=ev[i],ys[i];assert e['i']==y['i']==i and e['t']==y['reveal'] and e['u']==x['u']
        h.append(dict(sample_id=x['id'],i=i,pos=e['pos'],q=e['q'],t=e['t'],correct=1-y['miss'] if e['t']<x['cutoff'] else None))
    return h

def run_cases(out,release):
    engine,lib,db,items=launch()
    bank={v['q']:v['body'] for v in rows(first.external('lock01','bank.jsonl'))}
    source=rows(use(release,'samples.jsonl'))
    ev=rows(audited('events.jsonl'));ys=rows(audited('outcomes_A.jsonl'))
    assert len(source)==194 and len(set(t['id'] for t in source))==194
    audit=[];evidence=[];tests=[];pairs=[];cutoff_tests=[]
    for x in source:
        q=x['q'];sid=x['id'];cut=x['cutoff'];args=(sid,q,cut,bank[q]);role=x['role']
        hist=history(x,ev,ys)
        state=db.replay(*args[:3],hist,task=lib.TASK,version=lib.VERSION)
        r=engine.prepare(*args,history=hist)
        assert state['prefix_size']==x['prefix'] and state['cutoff']==cut
        assert (q in items)==(r.reason=='verified')
        base=dict(idx=x['idx'],u=x['u'],id=sid,q=q,role=role,verified=bool(r.receipt),image=x['image'],
                  routes=x['routes'],channels=x['channels']['same_condition_role']['n'])
        if not r.receipt:
            assert not r.public()
            answer=engine.respond(*args,r.receipt,'HLXNF')
            assert not answer['reference'] and answer['route']=='clarify'
            audit.append(dict(**base,cards=[],fallback=answer['shown'],plain={}))
            continue
        assert r.version==lib.VERSION and engine.prepare(*args)==r
        public=r.public()
        assert set(public)=={'current','text_only','image_flag','statistics','choices','cards','available','support_batches'}
        assert not any(v in str(public) for v in [sid,r.receipt,cut])
        for bad in ((sid+'!',q,cut,args[3]),(sid,q,cut+'!',args[3]),(sid,q,cut,args[3]+'!')):
            assert not engine.prepare(*bad).receipt
        # Excluded same-time rows have no bearing on the trusted prefix. Remove a visible row instead.
        visible_prefix=[v for v in hist if v['t']<cut]
        assert visible_prefix and len(visible_prefix)==x['prefix'] and engine.prepare(*args,history=visible_prefix)==r
        assert not engine.prepare(*args,history=visible_prefix[:-1]).receipt
        altered=visible_prefix[:-1]+[dict(visible_prefix[-1],correct=1-visible_prefix[-1]['correct'])]
        assert not engine.prepare(*args,history=altered).receipt
        assert (engine.prepare(*args,history=hist[:-1])==r)==(hist[-1]['t']>=cut)
        cutoff_tests.append(dict(role=role,idx=x['idx'],q=q,excluded=len(hist)-len(visible_prefix),
                   last_excluded=hist[-1]['t']>=cut,prior_removed_rejected=True,altered_rejected=True))
        assert engine.respond(*args,r.receipt+'!','HLXNF')['status']=='unverified'
        if pairs:
            assert r.receipt!=pairs[-1] and engine.respond(*args,pairs[-1],'HLXNF')['status']=='unverified'
        pairs.append(r.receipt)
        offer=engine._binder.offer(*args[:3])
        assert offer.visible()['cards']==public['cards']
        def respond(action):return engine.respond(*args,r.receipt,action)
        original={a:respond(a+'LXNF') for a in 'AH'}
        for a,v in original.items():
            assert v['gate']=='declined' and not v['reference'] and not v['relation']
            assert v['status']=='ready' and v['body']==v['shown']
        assert respond('ZLXNF')['status']=='invalid'
        cards=[]
        for (code,c),desc in zip(offer.cards,public['cards'],strict=True):
            evt=db.resolve(sid,q,cut,c.i,'same_condition_role')
            assert c.i in x['channels']['same_condition_role']['events']
            assert (c.q,c.correct,c.time)==(evt['q'],evt['correct'],evt['t']) and c.time<cut
            assert desc==dict(code=code,relation=c.bridge,outcome='对' if c.correct else '错')
            visible=c.i in x['card_ids'];assert visible==(c.i in x['channels']['same_condition_role']['visible'])
            fact=c.time.replace('T',' ')+f"，你在题[{c.q}]的这次作答中答"+('对' if c.correct else '错')+'了。'
            card=dict(code=code,event=c.i,old=c.q,visible=visible,relation=c.bridge,fact=fact,prior=c.correct)
            cards.append(card)
            for a in 'AH':
                for purpose in 'BPRN':
                    action=a+'L'+code+purpose+'F';y=respond(action)
                    expected='inconsistent' if purpose=='N' else 'accepted' if purpose=='B' or (purpose=='P')==bool(c.correct) else 'conflict'
                    ref=expected=='accepted' and purpose!='B';relation=expected=='accepted' and a=='H'
                    assert y['gate']==expected and y['reference']==ref and y['relation']==relation and y['status']=='ready'
                    assert y['body']==original[a]['body'] and y['shown']==(fact if ref else '')+(c.bridge if relation else '')+y['body']
                    tests.append(dict(idx=x['idx'],role=role,q=q,old=c.q,action=action,visible=visible,
                                gate=expected,reference=ref,relation=relation,body=y['body'],shown=y['shown']))
            evidence.append(dict(role=role,idx=x['idx'],q=q,**card))
        if not cards:assert respond('HLKPF')['gate']=='unavailable'
        audit.append(dict(**base,cards=cards,plain={a:v['body'] for a,v in original.items()},fallback=None))
    counts={}
    for name,n in [('dev',140),('fit',32),('validation',22)]:
        vv=[v for v in audit if v['role']==name];assert len(vv)==n
        ok=[v for v in vv if v['verified']];w=[v for v in vv if v['cards']];z=[v for v in w if any(t['visible'] for t in v['cards'])]
        counts[name]=dict(n=n,ready=len(ok),ready_questions=len({v['q'] for v in ok}),with_card=len(w),both=len(z),
             both_questions=len({v['q'] for v in z}),total_cards=sum(len(v['cards']) for v in w),
             gates=Counter(t['gate'] for t in tests if t['role']==name),only_backend=len(w)-len(z))
    lines(out/'samples.jsonl',audit);lines(out/'form_rules.jsonl',tests);lines(out/'events.jsonl',evidence)
    lines(out/'time.jsonl',cutoff_tests)
    write(out/'verified.json',dict(first=first.SEAL,second=BIND,source=release,plan=sha(ROOT/PLAN),
           api=0,updates=0,counts=counts,bad_requests=len(pairs)*8-1))
    print(counts)
def public(out,stage,claims):
    spec=read(use(stage,'verified.json'));assert spec['first']==first.SEAL and spec['second']==BIND
    assert spec['plan']==sha(ROOT/PLAN)
    by={v['idx']:v for v in rows(use(stage,'samples.jsonl')) if v['role']=='dev'}
    ref=defaultdict(dict)
    for t in rows(use(claims,'samples.jsonl')):
        if t['field']!='J':continue
        x=by[t['idx']];assert (x['id'],x['q'])==(t['id'],t['q'])
        available=[c for c in x['cards'] if c['visible']]
        hits=[c for c in available if c['old'] in t['ids']]
        name=t['model'];i=t['idx']
        ref[name][i]=dict(idx=i,q=x['q'],model=name,hash=t['input_hash'],verified=x['verified'],
              common=bool(available),hit=bool(hits),checked=[v['old'] for v in available],unsupported=t['unsupported'],
              quote=t['quote'],tag=t['tag'],math=t['finished'],reply=t['contents'])
    assert all(len(g)==140 for g in ref.values())
    assert all(len({v[i]['hash'] for v in ref.values()})==1 for i in by)
    stats={}
    for name,g in ref.items():
        vv=[z for z in g.values() if z['common']]
        stats[name]={'n':len(vv),'cited':sum(t['hit'] for t in vv),'assertion':sum(t['unsupported'] for t in vv),
           'both':sum(t['unsupported'] and t['hit'] for t in vv),'math':sum(t['math'] or 0 for t in vv)}
    lines(out/'samples.jsonl',[t for g in ref.values() for t in g.values() if t['common']])
    write(out/'summary.json',dict(stats=stats,stage=stage,claims=claims,api=0,updates=0))
    print(stats)
def run(out,mode,*args):
    {'cases':run_cases,'public':public}[mode](out,*args)
