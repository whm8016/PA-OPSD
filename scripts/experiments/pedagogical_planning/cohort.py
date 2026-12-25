"""A cutoff-safe panel. This module never reads tutor output, answers or judge files."""
from .common import *
from .events import sources,bank,received,key,fetch,canonical,verify_event
from functools import lru_cache
PRE=NEW/'实验约定.md'
PILOT=['245','419','1094','1101','1118','2288']
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def eligible(q):
    z=bank()[q]
    return bool(z['math']) and not z['image'] and not z['partial']
def family(q):
    if not eligible(q):return None
    a=bank()[q]['math'];op,c=a['operation'],a['condition']
    if c=='remainder':return 'remainder'
    if c in ('two_ends','conserve'):return 'transfer'
    if c=='outside' and op=='S':return 'outside'
    if c=='offset+' and op=='S':return 'offset'
    if c=='plain' and op=='D':return 'gap'
    if op=='allocation':return 'share'
    return None
def ordering(x):return digest('order1218/'+str(x['i']))
def choose(t):
    p,history=fetch(*key(t))
    if p['u']!=t['u']:raise ValueError('student mismatch')
    b=bank();nowq=b[t['q']];group=family(t['q'])
    assert group
    old=defaultdict(list)
    for e in history:
        if e['cluster']==nowq['cluster'] or family(e['q'])!=group:continue
        old[e['q']].append(e)
    candidates=[];ambiguous=[]
    for q,g in old.items():
        recent=max(e['t'] for e in g)
        h=[e for e in g if e['t']==recent]
        if len(set(e['y'] for e in h))!=1:
            ambiguous.append(q);continue
        event=canonical(min(h,key=lambda x:x['i']))
        assert verify_event(t,event)
        m=b[q]['math']
        score=[int(all(m[k]==nowq['math'][k] for k in ['operation','condition'])),
               int(m['goal']==nowq['math']['goal']),event['t'],-event['i']]
        candidates.append(dict(event=event,support=group,mixed=len({e['y'] for e in g})>1,
                        rank=score,attempts=len(g),also=[e['i'] for e in g]))
    candidates.sort(key=lambda x:x['rank'],reverse=True)
    def cluster(x):return x['event']['cluster']
    def outcome(x):return x['event']['y']
    selected=candidates[:1]
    if selected:
        rest=[x for x in candidates if cluster(x)!=cluster(selected[0])]
        if rest:selected.append(next((x for x in rest if outcome(x)!=outcome(selected[0])),rest[0]))
    selected.sort(key=lambda z:ordering(z['event']))
    return selected,ambiguous,len(candidates)
@lru_cache(maxsize=1)
def topology():
    facts=rows(F/'routes01/items.jsonl')
    # The old catalogue includes unused questions with unassigned clusters.
    # Check every key in the actual locked study population and exclude extras.
    indexed={x['q']:x for x in facts}
    assert len(indexed)==len(facts)
    assert all(indexed[q]['cluster']==b['cluster'] for q,b in bank().items())
    facts=[indexed[q] for q in bank()]
    paths={x['q']:set(x['paths']) for x in facts}
    up={q:set(s.rsplit(' > ',1)[0] for s in g if len(s.split(' > '))>=4) for q,g in paths.items()}
    return paths,up
def recalc(t):
    # Recompute public rate from only this person's timeline. Do not use any target outcome.
    p,past=fetch(*key(t));q=t['q'];b=bank()
    assert p['u']==t['u']
    paths,up=topology()
    allslots=defaultdict(list);local=defaultdict(list)
    for e in past:
        if not e['first'] or e['cluster']==b[q]['cluster']:continue
        allslots[e['t']].append(e['y'])
        r=e['q'];w=1. if paths[q]&paths[r] else .5 if up[q]&up[r] else 0.
        if w:local[e['t']].append((w,e['y'],e['i']))
    total=(sum(sum(g)/len(g) for g in allslots.values())/len(allslots)) if allslots else .75
    batches=[]
    for when in sorted(local)[-5:]:
        m=local[when];amount=sum(e[0] for e in m)
        batches.append(dict(t=when,ids=[e[2] for e in m],w=max(e[0] for e in m),rate=sum(w*y for w,y,j in m)/amount))
    found=dict(total=total,n=len(allslots),batches=batches,
        weight=sum(a['w'] for a in batches),success=sum(a['w']*a['rate'] for a in batches))
    own=(2*total+found['success'])/(2+found['weight'])
    return found,dict(own=own,total=total)
def cohort():
    people=list(sources()[0].values());tf={x['id']:x for x in frozen()}
    assert len(people)==700
    train=[t for t in people if t['split']=='train' and eligible(t['q'])]
    dev=[t for t in people if t['split']=='dev' and eligible(t['q'])]
    assert len(train)==78 and len(dev)==21 and len(set(t['q'] for t in dev))==14
    pilot=[min((p for p in train if p['q']==q),key=lambda t:digest('1218/'+t['sample_id'])) for q in PILOT]
    panel=[]
    for t in pilot+dev:
        assert family(t['q']) is not None
        selected,blocked,count=choose(t)
        s,r=recalc(t)
        if t['split']=='dev':
            source=tf[t['sample_id']]
            assert (source['u'],source['q'],source['t'])==(t['u'],t['q'],t['t'])
            assert source['current']==s and all(r[k]==source['score'][k] for k in r)
            r['other']=source['score']['other']
            if source['donor'] is not None:
                z=source['donor_state'];assert 1<=source['donor']<=420
                assert all(a['t']<t['t'] and all(sources()[1][j]['u']==source['donor'] for j in a['ids']) for a in z['batches'])
                assert r['other']==(2*r['total']+z['success'])/(2+z['weight'])
            else:assert r['other']==r['own']
        else:r['other']=r['total']
        panel.append(dict(**t,cluster=bank()[t['q']]['cluster'],family=family(t['q']),candidates=selected,
              conflicting=blocked,count=count,score=r,batches=len(s['batches']),weight=s['weight'],total_batches=s['n']))
    a={p['cluster'] for p in panel if p['split']=='train'};d={p['cluster'] for p in panel if p['split']=='dev'}
    assert not a&d
    return panel
def run(out):
    panel=cohort();dump(out/'samples.jsonl',panel)
    b=bank()
    roles=defaultdict(set)
    for x in panel:
        roles[x['q']].add('current')
        for e in x['candidates']:roles[e['event']['q']].add('old')
    data=[dict(q=q,body=b[q]['body'],math=b[q]['math'],used=sorted(v),family=family(q)) for q,v in sorted(roles.items())]
    dump(out/'items.jsonl',data)
    verified=dict(n=len(panel),items=len(data),plan=sha(PRE),rule=sha(C/'dev_policy.jsonl'),api=0,updates=0,
        state_inputs={k:sha(received(k)) for k in ['events.jsonl','people.jsonl','bank.jsonl']},splits={})
    for split in ['train','dev']:
        a=[p for p in panel if p['split']==split]
        info=dict(n=len(a),q=len({x['q'] for x in a}),selected=Counter(len(x['candidates']) for x in a),
              mixed_signs=sum(len({e['event']['y'] for e in x['candidates']})==2 for x in a),
              history=sum(len(x['candidates']) for x in a),local=sum(x['batches']>0 for x in a),
              delta_total=sum(abs(x['score']['own']-x['score']['total'])>1e-12 for x in a),
              delta_other=sum(abs(x['score']['own']-x['score']['other'])>1e-12 for x in a))
        verified['splits'][split]=info;print(split,info)
    write(out/'verified.json',verified)
