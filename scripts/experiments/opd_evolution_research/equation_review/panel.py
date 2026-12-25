"""Operational split from observed answers, before any generation."""
from .common import *
from ...study_cards.step_state.panel import components
from collections import Counter,defaultdict

def assignment(u):
    if u>560:return 'dev'
    if u>420:return 'stage'
    return 'screen' if h('user'+str(u))%100<23 else 'fit'

def cluster_map(it,Q):
    c=components(it,Q)
    # Extra near duplicate checks beyond pre-existing 0.62 masked-bigram rule.
    for group in ('103 1979 1331','245 772 1527 2192 3285 1033','2433 2294 2423 2293 2679','3816 3817',
                  '1292 2116','1487 2118 1923','414 1288','2384 1727','3284 3666','2431 610 1120 2101',
                  '1242 2822','1094 2278 1338 3494 1102','1334 2277 2398','1152 1141 1910 2234',
                  '608 1175 2232','2239 3493 334','414 418','2424 2288','2287 1123 1118',
                  '245 1035','259 770 3261 4132','3640 3641','771 3642','3254 2119',
                  '1105 2276','1154 1157 1142','1100 1096 1335','344 353 612 3495','329 333 3713'):
        keys={c[q] for q in group.split() if q in c}
        if not keys:continue
        for q in c:
            if c[q] in keys:c[q]=min(keys,key=int)
    return c

def cohort(table):
    people,ev,y,it=inputs()
    clu=cluster_map(it,table)
    held={clu[p['current']] for p in people[420:] if p['current'] in clu}
    split={c:('ext' if c in held or h('target'+c)%100<23 else 'screen' if h('reserve'+c)%100<20 else 'fit') for c in set(clu.values())}
    buckets=defaultdict(list)
    for p in people:
        u=p['u'];part=assignment(u)
        route=part if u<=420 else 'ext'
        e=ev[(u-1)*199:u*199]
        current=dict(q=p['current'],u=u,i=-u,t=p['time'],first=True)
        for r in e+[current]:
            q=r['q'];i=r['i']
            if q not in table or split[clu[q]]!=route or not r['first']:continue
            if i>=0 and (y[i] or r['t']>=p['time']):continue
            past=[z for z in e if z['t']<r['t']]
            repeat=sum(z['q']==q for z in past)
            if i>=0 and repeat:continue
            known=[z['i'] for z in past if z['first'] and it[z['q']]['cluster']!=it[q]['cluster'] and clu.get(z['q'])!=clu[q]]
            buckets[q].append(dict(u=u,i=i,q=q,t=r['t'],source='current' if i<0 else 'history',partition=part,split=route,
                   cluster=clu[q],repeat=repeat,last=known[-1] if known else None,prior_n=len(known),prior_correct=sum(y[j] for j in known)))
    used=Counter()
    cases=[]
    for q in sorted(buckets,key=lambda k:(len(buckets[k]),h(k))):
        xs=buckets[q]
        group=xs[0]['split']
        have=set()
        # Keep all original external targets. Select extra replays per question independently.
        current=sorted((x for x in xs if x['i']<0),key=lambda x:h(x['i']))
        for a in current if group=='ext' else current[:1]:
            cases.append(a);used[a['u']]+=1;have.add(a['u'])
        quota={'fit':2,'screen':1,'ext':1}[group]
        for a in sorted((x for x in xs if x['i']>=0),key=lambda x:(used[x['u']],h(x['i']))):
            if len(have)>=quota:break
            if a['u'] not in have:
                cases.append(a);used[a['u']]+=1;have.add(a['u'])
    assert len({t['i'] for t in cases})==len(cases)
    return sorted(cases,key=lambda t:h('order'+str(t['i']))),clu,split

def run(out,source):
    cfg=read(use(source,'verified.json'))
    assert cfg['roles']==sha(DIR/'roles.tsv')
    table={z['q']:z for z in rows(use(source,'samples.jsonl'))}
    cases,clu,split=cohort(table)
    info={}
    for k in ['fit','screen','ext']:
        group=[x for x in cases if x['split']==k]
        rest=[x for x in cases if x['split']!=k]
        for name in ['u','q','cluster']:
            assert not {x[name] for x in group}&{x[name] for x in rest}
        info[k]=dict(n=len(group),people=len(set(x['u'] for x in group)),qs=len(set(x['q'] for x in group)),
            clusters=len(set(x['cluster'] for x in group)),repeat=sum(bool(x['repeat']) for x in group),
            source=Counter(x['partition']+'_'+x['source'] for x in group),
            group=Counter(table[x['q']]['group'] for x in group))
        one={}
        for r in group:one.setdefault(r['q'],r)
        lines(out/(k+'_one.jsonl'),one.values())
        lines(out/(k+'.jsonl'),group)
    lines(out/'samples.jsonl',cases)
    write(out/'assignment.json',dict(clusters=clu,partition=split))
    write(out/'verified.json',dict(roles=cfg,info=info,plan=sha(ROOT/'研究约定.md'),api=0))
    print(info)
