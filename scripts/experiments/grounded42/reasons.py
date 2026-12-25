"""Bind returned Content comments to the very same person, reply, reference and scores, offline."""
from pathlib import Path
import hashlib,re,sys
from . import R,J,SRC,PIN,dump,lines,sha,read,rows
from .compare import flags
from .judge import deck,replay
from ..dk_joint42 import H

def source_index():
    prior=H/'audited.jsonl'
    assert sha(prior)==PIN[prior]
    older=rows(prior)
    index={d['hash']:d for d in older}
    assert len(index)==len(older)
    return index

def legacy(k,i,r,cache,archives,sc,ref):
    b=archives[k][i-1]
    assert r['id']==b['id'] and r[k]['scores']
    if k=='start':
        assert b['content']==r[k]['content']
        h=hashlib.sha256((b['id']+'\n'+b['content']).encode()).hexdigest()
        z=cache[h]
        assert h==b['key'] and z['id']==b['id'] and z['content']==b['content']
        assert z['score']==r[k]['scores']==b['scores']
        return dict(path=(H/'audited.jsonl').as_posix(),sha=PIN[H/'audited.jsonl'],key=h,
                    linkage='id+content+scores; original cached reference',reason=z['reason'])
    assert k in ('a','b')
    assert b['pred']==sc._norm_text(r[k]['content']) and b['gold']==ref[r['id']]
    assert deck.bind(sc,b['pred'],b['gold'])==b['key']
    rec=replay(sc,b,J/'content/calls')
    return receipt(rec,b['key'],r[k]['scores'])

def receipt(rec,key,scores):
    p=Path(rec['source'])
    assert p.suffix=='.score' and sha(p)==rec['sha']
    y=read(p)
    assert y['key']==key and y['scores']==scores==rec['scores'] and scores
    assert y['reason'] and y['error'] is None
    return dict(path=p.as_posix(),sha=sha(p),key=key,linkage='id+official_message+scores',reason=y['reason'])

def collect(loc):
    stats=read(loc/'stats.json')
    assert stats['answers']==sha(loc/'answers.jsonl')
    baseline=source_index()
    assert not read(J/'content/schedule.json')['aliases']
    legacy_files={'start':rows(J/'baseline.jsonl'),**{k:rows(J/'content'/(k+'.jsonl')) for k in ('a','b')}}
    scored={k:Path(v['p']) for k,v in stats['scored'].items() if k not in legacy_files}
    assert all(sha(p)==stats['scored'][k]['sha'] for k,p in scored.items())
    so={k:rows(p) for k,p in scored.items()}
    sc,refs=deck.source()
    ref={r['_key']:sc._norm_text(r['content']) for r in refs}
    by=[]
    for i,r in enumerate(rows(loc/'answers.jsonl'),1):
        assert r['i']==i
        records={}
        for k in stats['groups']:
            if not r[k]['scores']:
                records[k]=None
            elif k in legacy_files:
                records[k]=legacy(k,i,r,baseline,legacy_files,sc,ref)
            else:
                z=so[k][i-1];rec=z['record']
                assert z['id']==r['id'] and z['index']==i-1 and z['scores']==r[k]['scores']
                key=deck.bind(sc,sc._norm_text(r[k]['content']),ref[r['id']])
                assert key==z['key']
                if 'k'in rec:
                    assert rec['id']==r['id'] and rec['key']==key and rec['i']==i-1
                    records[k]=legacy(rec['k'],i,r,baseline,legacy_files,sc,ref)
                    assert r[rec['k']]['scores']==r[k]['scores'] and r[rec['k']]['content']==r[k]['content']
                else:
                    records[k]=receipt(rec,key,r[k]['scores'])
            if records[k]:
                assert isinstance(records[k]['reason'],str) and records[k]['reason'].strip()
                assert not re.search(r'\d+\|\|[a-f0-9]{44,}',records[k]['reason'])
        by.append(dict(i=i,q=r['q'],records=records))
    assert len(by)==140
    return by

def mean4(x):
    return sum(x['scores'][k+'_score'] for k in ('history','strategy','coherence','comprehension'))/4

def compare(data,a,b):
    """Positive changes favor the first named arm. No exclusion of unresolved text answers."""
    tally={f'{u}/{v}':[] for u in ('gain','same','lost') for v in ('win','tie','loss')}
    no_pair=[]
    for x in data:
        if x['image']:continue
        if not x[a]['scores'] or not x[b]['scores']:
            no_pair.append(x['i']);continue
        step=[flags(x[k]['mark']['code'])['safe_step'] for k in (a,b)]
        delta=mean4(x[a])-mean4(x[b])
        left=('lost','same','gain')[step[0]-step[1]+1]
        right='win' if delta>0 else ('tie' if delta==0 else 'loss')
        tally[left+'/'+right].append(x['i'])
    assert sum(map(len,tally.values()))+len(no_pair)==86
    return dict(n=86,missing=no_pair,counts={k:len(v) for k,v in tally.items()},indices=tally)

def summary(source,home):
    assert source.isalnum() and home.isalnum()
    f=R/source
    stats=read(f/'stats.json')
    data=rows(f/'answers.jsonl')
    result=collect(f)
    out=R/home
    out.mkdir()
    lines(out/'reasons.jsonl',result)
    comps={k:compare(data,*k.split('-')) for k in stats['pairs']}
    if 'clean-cleance' in comps:
        assert comps['clean-cleance']['counts']['lost/win']==18
    numbers={k:sum(bool(r['records'][k]) for r in result) for k in stats['groups']}
    assert all(numbers[k]==stats['stats'][k].get('ok',0) for k in stats['groups'])
    dump(out/'proof.json',dict(stats=sha(f/'stats.json'),source=source,program=sha(SRC/'reasons.py'),
         reasons=sha(out/'reasons.jsonl'),n=numbers,summary=comps,api=0,
         note='Only public final reason returned by the official parser. This comparison is post hoc.'))
    print(numbers)
    for k in ('clean-cleance','clean-b','b-rawce','math-clean','state-math','evolve-state','process-state'):
        if k in comps:print(k,comps[k]['counts'])

def attach(name,f,d):
    assert name.isalnum()
    home=R/name
    proof=read(home/'proof.json')
    assert proof['source']==f.name and proof['stats']==sha(f/'stats.json') and proof['program']==sha(SRC/'reasons.py')
    path=home/'reasons.jsonl'
    assert sha(path)==proof['reasons']
    for x,y in zip(d,rows(path),strict=True):
        assert (x['i'],x['q'])==(y['i'],y['q']) and x['answers'].keys()==y['records'].keys()
        for k,t in y['records'].items():
            assert bool(x['answers'][k]['grades'])==bool(t)
            if t:x['answers'][k]['reason']=t['reason']
    return sha(home/'proof.json')

if __name__=='__main__':summary(*sys.argv[1:])
