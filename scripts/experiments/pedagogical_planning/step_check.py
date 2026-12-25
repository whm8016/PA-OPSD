"""Only preverified current items are enabled. Reuse check elsewhere is arithmetic coverage alone."""
import copy,itertools
from .common import *
from .state_release import package,DIGEST
from .release_binding import ticket
from .events import key,sources
from .step_writer import Writer,make,GENERAL
from .step_arithmetic import solve
from .structure import group,REFERENCE,inspect_math
from .binding import fence
from .panels import encode
PLAN2=NEW/'可核步骤约定.md'
def reference():
    _,store=package()
    rows=[]
    for q in sorted(REFERENCE,key=int):
        it=store.get_item(q);m=it['math']
        inspect_math(q,m);z=solve(m)
        assert z['answers']==REFERENCE[q]
        rows.append(dict(q=q,item=ticket(it),op=m['op'],reference=REFERENCE[q],solution=z['solution'],image=it['has_image']))
    return rows
def draft(out,gate):
    _,store=package();items=reference()
    people=group('dev',gate)+group('train',gate)
    auth={t['item'] for t in items};w=Writer(store,auth)
    dump(out/'reviewed.jsonl',items)
    examples=[];checks=Counter();catalogue={}
    for t in people:
        args=key(t);q=t['q']
        s=store.get_state(*args);assert s['cutoff']==t['t']
        it=store.get_item(q)
        for h,b,f in itertools.product('AHU','OCL','SFW'):
            code=h+b+'XN'+f
            z=w.write(*args,code)
            assert z['reason']==('clarification' if h=='U' else 'verified_form')
            v=z['text'];assert v.count('？')==1
            screen=fence(v,True)
            # A problem about ages can refer to the past. Count false alarms as
            # blocked by the existing guard and leave the underlying wording intact.
            if screen!='keep':
                assert it['math']['op']=='G' and '过去' in v and fence(v.replace('过去',''),True)=='keep'
                checks['age_phrase_flagged']+=1
            assert not re.search('你已经|你刚才|你以前|做过|刚才|很擅长|你知道|你发现了',v)
            assert len(encode(v))<96
            proposal=dict(q=q,split=t['split'],plan=code,wording=v,length=len(encode(v)),screen=screen)
            assert catalogue.setdefault((q,code),proposal)==proposal
            checks['generated']+=1
        assert w.write(*args,'BAD')['text']==GENERAL;checks['invalid_plan']+=1
        assert w.write(args[0]+'x',*args[1:],'HCXNF')['text']==GENERAL;checks['invalid_key']+=1
        for k in range(4):
            def mutate():
                a=copy.deepcopy(it);m=a['math']
                if k==0:m['expression']='*'
                elif k==1:next(iter(m['givens'].values()))['expression']='999'
                elif k==2:m['roles'][next(iter(m['roles']))]='其他人'
                else:m['sought'][0]['expression']='0'
                return a
            class Changed:
                def get_item(self,x):return mutate()
                def get_state(self,*p,**kw):return store.get_state(*p,**kw)
            assert Writer(Changed(),auth).write(*args,'HCXNF')['reason']=='not_reviewed'
            checks['tampered_item']+=1
    assert len(catalogue)==540
    dump(out/'samples.jsonl',catalogue.values())
    seen=set();who,events=sources()
    for t in who.values():
        if t['split']!='train':continue
        u=t['u']
        for e in events[(u-1)*199:u*199]:
            if e['t']<t['t']:seen.add(e['q'])
    remove={store.get_item(t['q'])['cluster'] for t in rows(pin(gate,'samples.jsonl',NEW))
            if t['split'] in ('dev','train') and t['covered']}
    tests=[]
    for q in sorted(seen,key=int):
        it=store.get_item(q)
        if not it['math'] or it['has_image'] or it['cluster'] in remove:continue
        m=it['math'];reason='ok'
        try:solve(m)
        except (KeyError,ValueError,TypeError,IndexError) as exc:reason=str(exc)
        tests.append(dict(q=q,op=m['op'],passed=reason=='ok',reason=reason))
    dump(out/'reuse.jsonl',tests)
    report=dict(n=len(catalogue),checked=checks,longest=max(t['length'] for t in catalogue.values()),dev_unique=14,
        dev_people=19,train_questions=6,gate=gate,release=DIGEST,items=sha(out/'reviewed.jsonl'),plan=sha(PLAN2),
        script={k:sha(HERE/(k+'.py')) for k in ('step_check','step_arithmetic','step_writer','structure','release_binding')},
        static=dict(n=len(tests),passed=sum(t['passed'] for t in tests),reason=Counter(t['reason'] for t in tests),
            by_op={k:Counter(t['reason'] for t in tests if t['op']==k) for k in sorted(set(t['op'] for t in tests))}),api=0,updates=0)
    write(out/'verified.json',report);print(checks,report['longest'],report['static'])
def match(out,library,spoken):
    z=load(pin(library,root=NEW));assert z['plan']==sha(PLAN2) and z['release']==DIGEST
    assert all(sha(HERE/(k+'.py'))==v for k,v in z['script'].items())
    who={t['u']:t for t in group('dev',z['gate'])}
    signer={t['item'] for t in rows(pin(library,'reviewed.jsonl',NEW))}
    writer=Writer(package()[1],signer)
    book={(x['q'],x['plan']):x for x in rows(pin(library,'samples.jsonl',NEW))}
    items=[]
    for a in rows(pin(spoken,'samples.jsonl',NEW)):
        if a['fixed'] or a['u'] not in who:continue
        p=who[a['u']];plan=a['plan'];info=writer.write(*key(p),plan)
        assert info['text']==book[p['q'],plan[:2]+'XN'+plan[-1]]['wording']
        assert info['reason'] in ['verified_form','clarification']
        assert a['guide']==a['link']['fact']+a['link']['bridge']
        items.append(dict(u=p['u'],q=p['q'],condition=a['condition'],protocol=a['protocol'],plan=plan,
            header=a['guide'],status=a['link']['status'],previous=a['math'],displayed=a['display']!=None,
            previous_review=a['label']['code'],method=info['reason'],text=info['text'],now=a['guide']+info['text'],
            screen=fence(info['text'],True)))
    assert len(items)==16*2*6
    meta={}
    for v in ['single','multi']:
        selected=[x for x in items if x['protocol']==v and x['condition']=='own']
        assert len(selected)==16
        matrix={c:{x['u']:x for x in items if x['protocol']==v and x['condition']==c} for c in ('total','other','low','high','none','own')}
        def changed(a,b,k):return sum(x[k]!=matrix[b][i][k] for i,x in matrix[a].items())
        meta[v]=dict(n=len(selected),offered=sum(t['displayed'] for t in selected),previous_E=sum(t['previous_review'][1]=='E' for t in selected),
          previous_T=sum('T' in t['previous_review'] for t in selected),guides=sum(bool(t['header']) for t in selected),
          modes=Counter(t['method'] for t in selected),changed=sum(t['previous']!=t['text'] for t in selected),
          contrasts={a+'_'+b:{k:changed(a,b,k) for k in ['previous','text','header','now']} for a,b in [
            ('own','total'),('own','other'),('high','low'),('own','none')]})
    dump(out/'samples.jsonl',items)
    write(out/'verified.json',dict(people=16,rows=len(items),library=library,spoken=spoken,meta=meta,api=0,updates=0))
    print(meta)
def run(out,mode,*args):{'draft':draft,'match':match}[mode](out,*args)
