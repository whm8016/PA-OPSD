"""Exact mixtures over tied candidate *models*. No student-level ensembling."""
from .panel import *
from functools import lru_cache
from itertools import product
import json
P='parent'
def splits(cfg,scope):
    if scope=='nine':
        subjects=sorted(cfg['members'])
        for x in combinations(subjects,3):
            free=sorted(set(subjects)-set(x))
            for y in combinations(free,3):yield x,y,tuple(sorted(set(free)-set(y)))
    elif scope=='strict':
        gs=cfg['components']
        for ids in product([0,1,2],repeat=len(gs)):
            if len(set(ids))<3:continue
            yield tuple(tuple(sorted(c for g,j in zip(gs,ids) if j==k for c in g)) for k in range(3))
    else:raise ValueError(scope)
def rate(a):
    return {k:a[k]/a['n']*(2 if k=='joint' else 1) for k in ('ok','joint','bad','unclear','repair','regress','newA','newM','A','M')}
def count(data,group,k,soft):
    def fine(x):return x=='ok' or (soft and x=='unclear')
    total=Counter(n=0,ok=0,A=0,M=0,bad=0,unclear=0,joint=0,repair=0,regress=0,newA=0,newM=0)
    for qid in group:
        labels=data[qid]
        assert len(labels)==2
        total['joint']+=all(fine(v[k]) for v in labels.values())
        for r in labels.values():
            x=r[k];p=r[P]
            total.update(n=1,ok=int(fine(x)),A=int('A' in x),M=int('M' in x),bad=int(x in ('A','M','AM')),
                 unclear=int(x=='unclear'),repair=int(p in ('A','M','AM') and fine(x)),regress=int(fine(p) and not fine(x)),
                 newA=int('A' in x and 'A' not in p),newM=int('M' in x and 'M' not in p))
    return dict(total)
def protected(row,base):
    return row['regress']==0 and row['A']<=base['A'] and row['M']<=base['M']
def decisions(arms,nom,confirm):
    # no audit or final labels in these arguments
    def shortlist(safe):
        pool=[a for a in arms if not safe or protected(nom[a],nom[P])]
        if not pool:return [P]
        val=lambda a:(nom[a]['joint'] if safe else 0,nom[a]['ok'])
        best=max(map(val,pool))
        return [a for a in pool if val(a)==best]
    def gate(tags,protect):
        base=confirm[P]
        def ok(r):
            return r['ok']>=base['ok'] and (protected(r,base) if protect else r['bad']<=base['bad'])
        return [t if ok(confirm[t]) else P for t in tags]
    sal=shortlist(False);safe=shortlist(True)
    return dict(parent=[P],full=['full'],random=arms,full_gate=gate(['full'],False),full_guard=gate(['full'],True),
        random_gate=gate(arms,False),random_guard=gate(arms,True),top=sal,top_gate=gate(sal,False),
        protect=safe,protect_guard=gate(safe,True),top_guard=gate(sal,True),protect_gate=gate(safe,False))
def average(vals):
    return {k:sum(t[k] for t in vals)/len(vals) for k in vals[0]}
def load(panel,which):
    cfg=read(panel/'config.json')
    assert cfg['labels']==digest(panel/'scores.jsonl')
    data=defaultdict(lambda:defaultdict(dict))
    for r in rows(panel/'scores.jsonl'):
        topic=r['topic'];i=r['i']
        assert i in cfg['members'][topic] and i not in cfg['source']
        row=data[topic][i]
        assert r['tag'] not in row and r[which] in ('A','M','AM','ok','unclear')
        row[r['tag']]=r[which]
    assert len(data)==9 and all(set(row)==set(cfg['checks']) for t in data.values() for row in t.values())
    return cfg,data
def trial(panel,o,scope,which='label',soft=False):
    cfg,data=load(panel,which)
    arms=[k for k in cfg['checks'] if k!=P]
    @lru_cache(None)
    def scores(group):
        return {k:count(data,group,k,soft) for k in [P]+arms}
    stats=defaultdict(list);bytopic=defaultdict(lambda:defaultdict(list))
    for j,(a,b,c) in enumerate(splits(cfg,scope)):
        assert not (set(a)&set(b) or set(c)&(set(a)|set(b)))
        picks=decisions(arms,scores(a),scores(b))
        test=scores(c)
        best=max(test[t]['ok'] for t in arms)
        picks['oracle']=[k for k in arms if test[k]['ok']==best]
        out={}
        for name,choices in picks.items():
            def detail(k):
                r=test[k]
                return dict(**rate(r),accepted=int(k!=P),full=int(k=='full'),wins=int(r['ok']>test['full']['ok']),
                    losses=int(r['ok']<test['full']['ok']),nom_gain=(scores(a)[k]['ok']-scores(a)['full']['ok'])/(2*len(a)))
            agg=average([detail(k) for k in choices])
            stats[name].append(agg)
            for qid in c:
                bytopic[name][qid].append(sum(scores((qid,))[k]['ok'] for k in choices)/len(choices)/2)
            out[name]=dict(weights=dict(Counter(choices)),denom=len(choices),**agg)
        if which=='label' and not soft:
            add(o/(scope+'.jsonl'),dict(fold=j,nominate=a,confirm=b,readonly=c,results=out))
    summary={}
    for name,values in stats.items():
        q={k:sum(t)/len(t) for k,t in bytopic[name].items()}
        summary[name]=dict(**average(values),per_topic=q,macro=sum(q.values())/len(q))
    return dict(n=len(stats['full']),methods=summary)
def run(o):
    o.mkdir()
    panel=o.parent/'panel01'
    assert read(panel/'config.json')['proposal']==digest(o.parent/'预先约定.md')
    summary={}
    for scope in ['nine','strict']:
        for label,col,soft in [('base','label',False),('initial','initial',False),('soft','label',True)]:
            s=trial(panel,o,scope,col,soft)
            summary[scope+'_'+label]=s
            assert s['n']==(1680 if scope=='nine' else 36)
            if label=='base':
                for name,r in s['methods'].items():
                    print(scope,name,*[round(r[k]*100,2) for k in ('ok','joint','regress','repair','accepted','nom_gain','macro')])
    write(o/'summary.json',summary)
    write(o/'checks.json',dict(entry=digest(__file__),inputs=digest(panel/'config.json'),files={f.name:digest(f) for f in o.iterdir()}))
if __name__=='__main__':run(Path(sys.argv[1]))
