"""Train-only process reminder. Preserve the original seven-way comparison verbatim."""
from collections import Counter
import sys,re
import numpy as np
from . import R,SRC,read,rows,lines,sha,dump,fixture
from .adapt import E,LABEL,neutral,TIPS,situation
from .targets import guides,extend,freeze
from .probe import verify
from .transfer import measure,summary,decision
from .compare import contrast
from ..tutor_harness20.design import encode

F=R/'focused01'
ORDER=('clean','plain','process')
P=R/'过程提醒补充.md'

def donors(x,ms,src,g):
    assert (x['id'],x['q'],x['situation'])==(ms['id'],ms['q'],situation(ms))
    rows_=[s for s in src if s['kind']=='过程' and s['cond']==x['situation'] and
           s['id'].split('|')[0]!=x['id'].split('|')[0] and s['q']!=x['q'] and
           s['cluster']!=ms['cluster'] and s['topic']!=g[x['q']][0]]
    return rows_,len({s['cluster'] for s in rows_})

def prepare():
    setup=read(E/'setup.json')
    old=read(E/'locked.json')
    assert old['setup']==sha(E/'setup.json') and old['probe']==sha(E/'probe.jsonl')
    assert old['trainer']==sha(SRC/'probe_gpu.py') and old['boundaries']==sha(E/'boundaries.jsonl')
    for k,p in [('choices',E/'conditions.jsonl'),('source',E/'sources.jsonl'),('program',SRC/'adapt.py'),
                ('risks',SRC/'risks.tsv'),('matches',R/'targets/matches.jsonl')]:
        assert setup[k]==sha(p)
    g=guides()
    src=rows(E/'sources.jsonl')
    assert len(src)==63 and sum(s['kind']=='过程' for s in src)==22
    out=[];proof=[]
    hint=TIPS['过程'];control=neutral(hint)
    for x,ms,pre in zip(rows(E/'conditions.jsonl'),rows(R/'targets/matches.jsonl'),rows(E/'probe.jsonl'),strict=True):
        keep,n=donors(x,ms,src,g)
        assert pre['id']==x['id'] and pre['i']==x['i']==ms['i'] and pre['prompts']==x['prompts']
        assert x['count']['过程']==n and x['reason']!='过程'
        c=dict(teacher=x['prompts']['checked'])
        ps=dict(clean=x['prompts']['clean'],plain=extend(c,LABEL+control)['teacher'],
                process=extend(c,LABEL+(hint if n>=2 else control))['teacher'])
        lens={k:len(encode(v)) for k,v in ps.items()}
        assert list(ps)==list(ORDER) and lens['plain']==lens['process'] and max(lens.values())+192<=32768
        assert (ps['plain']!=ps['process'])==(n>=2)
        proof.append(dict(i=x['i'],id=x['id'],q=x['q'],cond=x['situation'],lengths=lens,clusters=n,
                          sources=[s['i'] for s in keep],sent=n>=2))
        out.append(dict(pre,prompts=ps))
    assert len(out)==128
    F.mkdir(exist_ok=True)
    for k,vs in [('probe',out),('links',proof)]:
        path=F/(k+'.jsonl')
        if not path.exists():lines(path,vs)
        assert rows(path)==vs
    counts=[x['clusters'] for x in proof]
    meta=dict(n=128,protocol=sha(P),primary=sha(E/'locked.json'),program=sha(SRC/'focus.py'),
        runner=sha(SRC/'probe.py'),trainer=old['trainer'],boundaries=old['boundaries'],probe=sha(F/'probe.jsonl'),
        links=sha(F/'links.jsonl'),guides=sha(SRC/'relations.tsv'),control=control,hint=hint,
        active=sum(t['sent'] for t in proof),lo=min(counts),hi=max(counts),groups=dict(Counter(t['cond'] for t in proof)))
    if not (F/'locked.json').exists():dump(F/'locked.json',meta)
    assert read(F/'locked.json')==meta
    print('process',meta['active'],meta['lo'],meta['hi'],meta['groups'])
    return out

def paired(data,ref):
    d={}
    for f in ('fault','first','mass','question','target','sample','first8','head'):
        items=[r for r in data if f in r['arms']['process']]
        if items:
            q=[r['q'] for r in items]
            arr=lambda k:np.array([r['arms'][k][f] for r in items])
            d[f]=dict(questions=len(set(q)),**contrast(arr('process'),arr(ref),q))
    return d

def gate(primary,panels):
    verdict={}
    for name in ('plain','state'):
        comparison='process-'+name
        all_=panels['all']['pairs'][comparison]
        p=panels['process']['pairs'][comparison]
        assert all_['fault']['n']==56 and p['fault']['n']==20 and all_['question']['n']==128
        a=all_['fault']['mean'];b=p['fault']['mean'];q=all_['question']['mean']
        verdict[name]=dict(fault=a,process=b,question=q,qualifies=bool(a<0 and b<0 and q>=-.03))
    passed=all(d['qualifies'] for d in verdict.values())
    return dict(criteria=verdict,potential=passed,primary=primary,
                train='evolve' if primary else ('process' if passed else None))

def score(first,second,base,folder):
    assert re.fullmatch('probe_fit[0-9]{2}',first) and re.fullmatch('focus_fit[0-9]{2}',second)
    assert folder.isalnum() and base.isalnum()
    payload=prepare()
    j=R/first;k=R/second;h=R/base
    verify(j);verify(k)
    original=read(h/'stats.json')
    assert original['verified']==sha(j/'verified.json') and original['source']==sha(h/'rows.jsonl')
    assert original['decision']==decision(original['panel']['all']['pairs'])
    assert original['script']==sha(SRC/'transfer.py') and original['prereq']==sha(E/'locked.json')
    data=[]
    for u,v,w,z in zip(rows(j/'result/measurements.jsonl'),rows(k/'result/measurements.jsonl'),
                       rows(E/'boundaries.jsonl'),rows(h/'rows.jsonl'),strict=True):
        assert u['i']==v['i']==w['i']==z['i'] and u['id']==v['id']==w['id']==z['id']
        assert u['conditions']['clean']==v['conditions']['clean']
        r={c:measure(rec,w) for c,rec in u['conditions'].items()}
        assert z['arms']==r and z['risk']==w['risk'] and w['q']==z['q']
        r.update({c:measure(rec,w) for c,rec in v['conditions'].items()})
        data.append(dict(z,arms=r))
    assert len(data)==128
    panels={}
    for label,ls in [('all',data),('flagged',[a for a in data if 'fault' in a['arms']['plain']]),
                     ('process',[a for a in data if a['risk']=='过程'])]:
        assert all('fault' in a['arms']['plain'] for a in ls) or label=='all'
        panels[label]=dict(n=len(ls),summary={c:summary(ls,c) for c in data[0]['arms']},
            pairs={'process-'+ref:paired(ls,ref) for ref in ('plain','state','checked','evolve')})
    choose=gate(original['decision']['formal'],panels)
    dest=R/folder;dest.mkdir()
    lines(dest/'rows.jsonl',data)
    stats=dict(verified=[sha(t/'verified.json') for t in (j,k)],primary=sha(h/'stats.json'),
        original=base,run=[first,second],locked=sha(F/'locked.json'),anchor_matches=128,script=sha(SRC/'focus.py'),
        decision=choose,panel=panels,source=sha(dest/'rows.jsonl'))
    dump(dest/'stats.json',stats)
    print(choose)
    if choose['train']=='process':
        assert not (R/'targets/evolve.json').exists()
        z=fixture('state')
        updated=[dict(x,teacher=y['prompts']['process']) for x,y in zip(z,payload,strict=True)]
        assert all(x['id']==y['id'] and c['teacher']==d['prompts']['state'] and x['teacher']!=c['teacher']
                   for x,y,c,d in zip(updated,payload,z,rows(E/'conditions.jsonl'),strict=True))
        freeze('process',updated,dict(changed=128,same_ce=128,parent=sha(R/'targets/state.jsonl'),
            checked=sha(dest/'stats.json'),proof=sha(F/'locked.json'),measured=second,feedback=sha(F/'links.jsonl')))
    if choose['train']:allowed(choose['train'])

def allowed(arm):
    assert arm in ('evolve','process')
    targets=R/'targets'
    x=read(targets/(arm+'.json'))
    assert not (targets/('process.json' if arm=='evolve' else 'evolve.json')).exists()
    candidates=[]
    for f in R.glob('*/stats.json'):
        if not (f.parent/'rows.jsonl').exists():continue
        p=read(f)
        if p.get('locked')==sha(F/'locked.json') and ('primary' in p and 'decision' in p):
            if p['primary' if arm=='evolve' else 'locked']!=x['checked' if arm=='evolve' else 'proof']:continue
            if arm=='process' and sha(f)!=x['checked']:continue
            candidates.append((f,p))
    assert len(candidates)==1
    f,p=candidates[0];base=R/p['original']/'stats.json'
    assert p['script']==sha(SRC/'focus.py') and p['primary']==sha(base) and p['source']==sha(f.parent/'rows.jsonl')
    assert p['verified']==[sha(R/d/'verified.json') for d in p['run']]
    assert p['decision']==gate(read(base)['decision']['formal'],p['panel']) and p['decision']['train']==arm
    assert x['parent']==sha(targets/'state.jsonl') and x['proof']==sha((E if arm=='evolve' else F)/'locked.json')
    src=rows(E/'conditions.jsonl' if arm=='evolve' else F/'probe.jsonl')
    assert fixture(arm)==[dict(a,teacher=b['prompts'][arm]) for a,b in zip(fixture('state'),src,strict=True)]
    assert sha(P)==read(F/'locked.json')['protocol'] and p['anchor_matches']==128

if __name__=='__main__':
    cmd,*args=sys.argv[1:]
    if cmd=='prepare':prepare()
    elif cmd=='score':score(*args)
    elif cmd=='allowed':allowed(*args)
    else:raise ValueError(cmd)
