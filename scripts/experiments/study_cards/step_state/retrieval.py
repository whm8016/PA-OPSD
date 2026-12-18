"""Frozen two-item retrieval policies for public response histories. No prediction target in the ranker."""
from collections import Counter
from itertools import combinations
from .io import sha,rows,use,read,write,lines
from .panel import body,h
from .stream import full_data,grams
from .separate import action
from .assess import paired
from . import DIR,ROOT

METHODS=['rule','text','tags','joint','qwen','oracle']

def choices(primary,history,bank,catalog,now):
    q=primary
    prev=[x for x in history if x['t']<now]
    n=Counter(e['q'] for e in prev)
    g=[e for e in prev if n[e['q']]==1 and e['q']!=q and e['q'] in bank and
       bank[e['q']]['held'] and bank[e['q']]['cluster']!=bank[q]['cluster']]
    w=grams(body(catalog[q]['body']));labels=set(catalog[q]['tags'])
    def rank(e):
        p=e['q'];a=catalog[p]
        z=grams(body(a['body']));b=set(a['tags'])
        return (len(labels&b)/len(labels|b)+len(w&z)/max(1,len(w|z)),e['t'],h(p))
    g.sort(key=rank,reverse=True)
    pairs=[(a,b) for a,b in combinations(g,2) if bank[a['q']]['cluster']!=bank[b['q']]['cluster']]
    assert pairs
    return g,pairs

def rank_keys(method,pair,q,map0,results,it):
    if method=='original':return (0,)
    if method=='recent':return tuple(sorted((p['t'] for p in pair),reverse=True))
    if method=='variety':return (len({results[p['i']] for p in pair}),)
    if method=='exacttag':return (sum(it[q]['tags'][-1]==it[e['q']]['tags'][-1] for e in pair),)
    k,variant=method.split('.')
    matches=[p for p in pair if map0[q][k]==map0[p['q']][k]]
    variety=len({results[p['i']] for p in matches}) if variant=='two' else 0
    return (variety,len(matches))

def score_choice(k,q,pair,mapping,y,rev):
    pair=pair[::-1] if rev else pair
    outs={};facts=[y[p['i']] for p in pair]
    qs=[p['q'] for p in pair]
    for m in METHODS:
        outs[m]=action(mapping[q][m],[mapping[t][m] for t in qs],facts)
    truth=outs['oracle']
    hit='1' in truth[1:];miss='2' in truth[1:]
    exact=outs[k]==truth
    wrong=any(v!='0' and t=='0' for t,v in zip(truth[1:],outs[k][1:]))
    stats=dict(win=int(hit),loss=int(miss),both=int(hit and miss),refs=sum(x!='0' for x in truth[1:]),
       none=int(not hit and not miss),wrong=int(wrong),right=int(exact),used=int(hit and miss and exact),
       recall=int(hit and any(t==v=='1' for t,v in zip(truth[1:],outs[k][1:]))))
    return dict(ids=[x['i'] for x in pair],qs=qs,sign=facts,outputs=outs),stats

def run(out,mode,source,single,prior=None):
    cfg=dict(source=sha(use(source,'samples.jsonl')),single=sha(use(single,'mapping.json')),code=sha(DIR/'retrieval.py'),
        plan=sha(ROOT/'旧题怎么选.md'),api=0)
    write(out/'settings.json',cfg)
    examples=[x for x in rows(use(source,'samples.jsonl')) if x['u']>420]
    bank={x['q']:x for x in rows(use(source,'math.jsonl'))}
    ev,y,p,it,qm=full_data(True)
    mapping=read(use(single,'mapping.json'))
    if mode=='smoke':examples=examples[:8]+examples[-8:]
    else:assert mode=='full' and cfg==read(use(prior,'settings.json')) and len(examples)==208
    choices0=['original','recent','variety','exacttag']+[m+'.'+v for m in METHODS for v in ['match','two']]
    sample=[]
    for x in examples:
        q=x['q'];i=x['i'];u=x['u'];t=x['t']
        g,pairs=choices(q,ev[(u-1)*199:u*199],bank,it,t)
        parts={};scores={}
        for name in choices0:
            key=name.split('.')[0] if '.' in name else 'text'
            top=max(pairs,key=lambda z:rank_keys(name,z,q,mapping,y,it))
            info,z=score_choice(key,q,top,mapping,y,h('order'+str(i))%2)
            parts[name]=info;scores[name]=z
            if name=='original':
                assert info['ids']==x['old'] and info['outputs']['oracle']==x['code']
            # Pair the same evaluator with the original two retrieved records.
            if '.' in name:
                prev=dict(scores['original'])
                prev.update(score_choice(key,q,pairs[0],mapping,y,h('order'+str(i))%2)[1])
                scores[key+'.original']=prev
        assert all(z['both']<=scores['oracle.two']['both'] for z in scores.values())
        candidates=dict(win=0,loss=0)
        for pair in pairs:
            _,k=score_choice('oracle',q,pair,mapping,y,0)
            for key in candidates:candidates[key]|=k[key]
        sample.append(dict(u=u,i=i,q=q,qs=x['qs'],cluster=x['cluster'],part=x['part'],current=x['current'],n=len(g),
            pool=[v['i'] for v in g],available=candidates,choices=parts,scores=scores))
    lines(out/'samples.jsonl',sample)
    if mode=='smoke':print('paired',len(sample));return
    contrasts=[(m+'.'+k,m+'.original') for m in METHODS for k in ('match','two')]
    contrasts.extend((m+'.two',m+'.match') for m in METHODS)
    contrasts+= [(m+'.two','variety') for m in METHODS]+[('variety','original'),('recent','original'),('exacttag','original')]
    for name in ('all','stage','dev'):
        part=[x for x in sample if name=='all' or x['part']==name]
        counts={k:dict(Counter({v:sum(e['scores'][k][v] for e in part) for v in a})) for k,a in part[0]['scores'].items()}
        upper={k:sum(x['available'][k] for x in part) for k in ['win','loss']}
        pairs0={k:paired(part,contrasts,{q:r['cluster'] for q,r in bank.items()},k) for k in ['both','used','wrong','win','loss','right']}
        upper['both']=counts['oracle.two']['both']
        write(out/(name+'.json'),dict(counts=counts,n=len(part),upper=upper,paired=pairs0))
        print(name,len(part),upper,{k:v['both'] for k,v in counts.items() if not k.endswith('.original')})
    write(out/'checks.json',dict(n=len(sample),seed=1218,reps=5000,source=source,method=single,api=0))
