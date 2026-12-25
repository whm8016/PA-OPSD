"""Cutoff-respecting fact index. Never use a future outcome to pick a preceding event."""
from .common import *
from functools import lru_cache
LOCK=STATE/'lock01'
def received(name):
    v=load(LOCK/'status.json')
    assert v['status']=='done' and sha(LOCK/name)==v['files'][name]['sha256']
    return LOCK/name

def source(folder,name):
    f=S/folder/name
    incoming=load(received('inputs.json'))
    assert incoming[str(f.relative_to(PROJECT))]==sha(f),f
    return f

@lru_cache(maxsize=1)
def bank():
    b=rows(received('bank.jsonl'))
    assert len({x['q'] for x in b})==len(b)
    return {x['q']:x for x in b}

@lru_cache(maxsize=1)
def sources():
    people=rows(received('people.jsonl'))
    rawp=[];events=[];scores=[]
    for f in ('inventory01','replica01'):
        rawp.extend(rows(source(f,'samples.jsonl')))
        events.extend(rows(source(f,'events.jsonl')))
        scores.extend(rows(source(f,'labels.jsonl')))
    assert len(people)==len(rawp)==700 and len(events)==len(scores)==139300
    index={}
    for x,p in zip(people,rawp,strict=True):
        assert (x['sample_id'],x['q'],x['t'],x['u'])==(p['id'],p['current'],p['time'],p['u'])
        assert x['split'] in ['train','stage','dev']
        key=x['sample_id'],x['q'],x['t']
        assert key not in index
        index[key]=x
    b=bank()
    with received('events.jsonl').open(encoding='utf8') as f:
        for i,(s,e,y) in enumerate(zip(f,events,scores,strict=True)):
            a=json.loads(s)
            assert a['i']==e['i']==y['i']==i
            assert all(a[k]==e[k] for k in ('q','u','pos','first','t'))
            assert a['u']==1+i//199 and a['cluster']==b[a['q']]['cluster']
            assert a['split']==rawsplit(a['u']) and y['y'] in (0,1)
            e.update(y=int(y['y']),cluster=a['cluster'])
    return index,events

def rawsplit(u):
    return 'train' if u<=420 else 'stage' if u<=560 else 'dev'

def fetch(identifier,current,cutoff):
    index,events=sources()
    person=index[identifier,current,cutoff]
    u=person['u'];sl=events[(u-1)*199:u*199]
    assert all(x['u']==u for x in sl)
    return person,tuple(e for e in sl if e['t']<cutoff)

def key(t):
    return t.get('id',t.get('sample_id')),t['q'],t['t']

def canonical(event):
    return {k:event[k] for k in ('i','u','pos','q','t','y','cluster')}

def verify_event(t,c):
    who,ev=fetch(*key(t))
    if not isinstance(c,dict) or type(c.get('i')) is not int:return False
    x=next((e for e in ev if e['i']==c['i']),None)
    return x is not None and all(type(c.get(k)) is type(v) and c[k]==v for k,v in canonical(x).items())

def run(out):
    idx,ev=sources()
    b=bank()
    people=frozen()
    matches=[];cases=[]
    for t in people:
        p,past=fetch(*key(t));assert p['u']==t['u'] and p['split']=='dev'
        by_q=defaultdict(list)
        for e in past:by_q[e['q']].append(e)
        info=[]
        for v in t['card']:
            records=by_q[v['q']]
            possible=[e for e in records if e['t']==v['t'] and e['y']==v['y']]
            assert possible and all(verify_event(t,canonical(x)) for x in possible)
            audit=dict(u=t['u'],q=t['q'],cutoff=t['t'],old=v['q'],t=v['t'],y=v['y'],
                  candidates=[a['i'] for a in possible],all_events=[canonical(e) for e in records],
                  conflicting=len({x['y'] for x in records})>1,
                  tied_conflict=len({x['y'] for x in records if x['t']==v['t']})>1)
            matches.append(audit);info.append(audit)
        m=b[t['q']]['math']
        cases.append(dict(u=p['u'],q=t['q'],cluster=t['cluster'],cutoff=t['t'],events=len(past),ties=not t['strict'],
            includes_math=bool(m),full_math=bool(m) and not b[t['q']]['partial'] and not b[t['q']]['image'],
            has_image=b[t['q']]['image'],card=len(info),conflict=sum(a['conflicting'] for a in info),
            exact=sum(a['old']==t['q'] for a in info)))
    dump(out/'samples.jsonl',cases);dump(out/'citations.jsonl',matches)
    meta=dict(n=len(people),all_people=len(idx),checked=len(ev),total_cards=len(matches),
          timeline=sum(v['events'] for v in cases),cold=sum(not v['card'] for v in cases),
          current_is_old=sum(v['exact'] for v in cases),correct=sum(a['y'] for a in matches),
          conflicting=sum(a['conflicting'] for a in matches),tied=sum(a['tied_conflict'] for a in matches),
          ambiguous=sum(len(a['candidates'])>1 for a in matches),images=sum(x['has_image'] for x in cases),
          full_math=sum(v['full_math'] for v in cases),
          hashes={p:sha(received(p)) for p in ['events.jsonl','bank.jsonl','people.jsonl','inputs.json']},api=0)
    write(out/'verified.json',meta);print(meta)
