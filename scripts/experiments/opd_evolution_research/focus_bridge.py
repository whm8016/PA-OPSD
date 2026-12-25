"""Isolate the new mathematical opening on a fixed, historical request, no data for model training."""
from .common import *
from . import rules as r
import importlib.util,sys
from collections import Counter,defaultdict
from itertools import product

PLAN='三种数学起点核对约定.md'
PKG=r.SECOND.parent/'package03'
MAN='be6771d057966547aeff9e86548dd14dd165e179adf0e916dce39ea99a35e9de'

def versions():
    old,lib,db,items=r.launch()
    path=PKG/'delivery'
    assert sha(PKG/'verified.json')=='8d4ff5584946a839aa6612dde644a15e4af1b7ad6e1158c32df6eddd963a7996'.lower()
    cfg=read(PKG/'verified.json');m=read(path/'manifest.json')
    assert sha(path/'manifest.json')==cfg['sha']==MAN and cfg['files']==m['files']
    assert all(sha(path/k)==v for k,v in m['files'].items())
    assert m['version']==lib.VERSION and m['release']==r.first.SEAL==cfg['release'] and len(items)==m['items']
    folder=path/'longtutor_planning'
    pkg=importlib.util.spec_from_file_location('_planning03',folder/'__init__.py',submodule_search_locations=[str(folder.resolve())])
    mod=importlib.util.module_from_spec(pkg);sys.modules[pkg.name]=mod;pkg.loader.exec_module(mod)
    release=r.first.PACKAGE/'handoff03/release'
    return old,mod.Harness(release),mod.FocusHarness(release)

def separate(a,b,action,card=None):
    assert a['status']==b['status']=='ready' and a['action']==b['action']==action
    assert all(a[t]==b[t] for t in ('gate','route','reference','relation','screen'))
    if action[1]=='L' or action[0]=='U':assert a==b
    if not card:
        assert not b['reference'] and not b['relation']
        before=''
    else:
        cause=action[3]
        ok=cause=='B' or (cause in 'PR' and (cause=='P')==bool(card['prior']))
        assert b['gate']==('accepted' if ok else 'inconsistent' if cause=='N' else 'conflict')
        assert b['reference']==(ok and cause in 'PR') and b['relation']==(action[0]=='H' and ok)
        before=(card['fact'] if b['reference'] else '')+(card['relation'] if b['relation'] else '')
    assert all(y['shown']==before+y['body'] for y in (a,b))
    return dict(status=b['gate'],action=action,reference=b['reference'],relation=b['relation'],
         front=before,body=a['body'],replacement=b['body'],changed=a['body']!=b['body'],
         old_shown=a['shown'],shown=b['shown'],first_component_changed=not before and a['body']!=b['body'])

def run(out,stage):
    main=read(use(stage,'verified.json'))
    assert main['second']==r.BIND and main['first']==r.first.SEAL
    release=main['source']
    cases=rows(use(release,'samples.jsonl'));prior=rows(use(stage,'samples.jsonl'))
    bank={v['q']:v['body'] for v in rows(r.first.external('lock01','bank.jsonl'))}
    ev=rows(r.audited('events.jsonl'));ys=rows(r.audited('outcomes_A.jsonl'))
    engines=versions()
    records=[];check=[];groups=defaultdict(list)
    for a,b in zip(cases,prior,strict=True):
        args=(a['id'],a['q'],a['cutoff'],bank[a['q']])
        hist=r.history(a,ev,ys)
        requests=[h.prepare(*args,history=hist) for h in engines]
        x=requests[0]
        assert all((y.version,y.receipt,y.reason,y.public())==(x.version,x.receipt,x.reason,x.public()) for y in requests)
        assert bool(x.receipt)==b['verified'] and b['id']==a['id'] and b['role']==a['role']
        key=dict(idx=a['idx'],q=a['q'],role=a['role'],verified=b['verified'],cards=len(b['cards']),
                public_hash=hashstr(json.dumps(x.public(),ensure_ascii=False,sort_keys=True)))
        check.append(key)
        def compare(action):
            old,same,new=(e.respond(*args,x.receipt,action) for e in engines)
            assert old==same
            return old,new
        if not b['verified']:
            old,new=compare('HOXNF');assert old==new and new['shown']==b['fallback'] and not new['reference']
            continue
        for level,start,follow in product('AHU','OCL','SFW'):
            code=level+start+'XN'+follow
            v=separate(*compare(code),code)
            records.append(dict(**key,**v,card=None))
            groups[(a['role'],a['idx'],level,follow)].append(v)
            if level=='U':continue
            for c,cause in product(b['cards'],'BPRN'):
                alt=level+start+c['code']+cause+follow
                w=separate(*compare(alt),alt,c)
                assert (w['body'],w['replacement'])==(v['body'],v['replacement'])
                records.append(dict(**key,**w,card=c['old'],visible=c['visible']))
    assert len(check)==194 and sum(v['verified'] for v in check)==24
    agg={}
    for k in ('dev','fit','validation'):
        vals=[v for v in records if v['role']==k]
        g=[v for (role,_,level,_),v in groups.items() if role==k and level!='U']
        assert all(len(y)==3 for y in g)
        def diff(l):
            return dict(n=len(l),changed=sum(x['changed'] for x in l),first=sum(x['first_component_changed'] for x in l),
              facts=sum(x['reference'] for x in l),relation=sum(x['relation'] for x in l),gate=Counter(x['status'] for x in l))
        agg[k]=dict(people=len({v['idx'] for v in vals}),q=len({v['q'] for v in vals}),triples=len(g),
             old=Counter(len({v['body'] for v in u}) for u in g),
             changed=Counter(len({v['replacement'] for v in u}) for u in g),
             no_card=diff([v for v in vals if not v['card'] and v['action'][0]!='U']),
             card=diff([v for v in vals if v['card']]),clarify=diff([v for v in vals if v['action'][0]=='U']))
    lines(out/'samples.jsonl',check);lines(out/'outputs.jsonl',records)
    write(out/'verified.json',dict(n=len(records),stats=agg,first=r.first.SEAL,prior=r.BIND,current=MAN,
        source=stage,plan=sha(ROOT/PLAN),api=0,updates=0))
    print(agg)
