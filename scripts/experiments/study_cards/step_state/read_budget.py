"""Exact selective access to verified response records. Only an explicit call to fetch opens a mixed block."""
from math import comb,prod
from itertools import product,combinations
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
from .io import sha,rows,read,write,use,lines
from . import DIR,ROOT,SEED
from .recoverability import unrank
from .retrieval import choices,h,paired
from .replicate_retrieval import provider,estimate
from .stream import full_data
from .new_pairs import ARMS

PLAN='精确复原检索输入.md'
def alternatives(n,k,m):
    """Distinct projected status vectors, weighted by full-log multiplicity."""
    assert 0<=k<=n and 1<=m<=n
    vs=[]
    for s in range(max(0,k-n+m),min(k,m)+1):
        r=comb(n-m,k-s)
        for subset in combinations(range(m),s):
            vs.append((tuple(int(i in subset) for i in range(m)),r))
    assert sum(c for _,c in vs)==comb(n,k)
    return vs

def plan(domains,costs,output):
    """Worst-case *and* minimum average cost, with independent choices of next block.
    In a state, -1 is an unopened block. Mass counts full completions, including
    multiplicities of constrained candidate vectors, so the average objective uses exact integers.
    """
    size=list(map(len,domains));assert all(d>=2 for d in size) and len(costs)==len(size)
    empty=(-1,)*len(size)
    def child(x,g,id):return x[:g]+(id,)+x[g+1:]
    def vals(x,g):return [solve(child(x,g,v)) for v in range(size[g])]
    @lru_cache(None)
    def solve(x):
        if -1 not in x:
            mass=prod(domains[g][v][1] for g,v in enumerate(x))
            return (output(x),0,-1,0,-1,mass)
        # The children of any one split partition all remaining logs.
        hi=[];avg=[];mass=None
        for g,v in enumerate(x):
            if v!=-1:continue
            a=vals(x,g)
            z=sum(p[5] for p in a)
            assert mass is None or z==mass
            mass=z
            if a[0][0] is not None and all(r[0]==a[0][0] for r in a):
                assert not hi
                return (a[0][0],0,-1,0,-1,mass)
            hi.append((costs[g]+max(p[1] for p in a),g))
            avg.append((costs[g]*mass+sum(p[3] for p in a),g))
        return (None,*min(hi),*min(avg),mass)
    root=solve(empty)
    assert root[5]==prod(sum(z[1] for z in w) for w in domains)
    assert root[3]<=root[1]*root[5]
    def play(index,fetch):
        x=empty;seen=[]
        while True:
            point=solve(x)
            if point[0] is not None:return point[0],seen
            g=point[index];assert g not in seen and x[g]==-1
            seen.append(g)
            x=child(x,g,fetch(g))
    return root,play,solve

def brute(domains,costs,answers):
    # Independent top-down partition of a small explicit list, no state memoization.
    def branch(indices,free):
        if len({answers[i] for i in indices})==1:return 0,0
        cand=[]
        for g in free:
            split=defaultdict(list)
            for i in indices:split[i[g]].append(i)
            if len(split)==1:continue
            child=[branch(z,free-{g}) for z in split.values()]
            mass=sum(prod(domains[l][v][1] for l,v in enumerate(i)) for i in indices)
            cand.append([costs[g]+max(r[0] for r in child),mass*costs[g]+sum(r[1] for r in child)])
        return tuple(map(min,zip(*cand)))
    return branch(list(answers),set(range(len(domains))))

def codec(block):
    assert len(block['payload'])==block['bits']
    return dict(zip(block['ids'],unrank(block['n'],block['k'],int(block['payload'] or '0',2)),strict=True))

def stable_rule(q,g,pairs,pred,policy):
    """Neither truth labels, times after the query, nor any learner outcomes are passed."""
    fallback=tuple(e['i'] for e in pairs[0])
    eligible=[]
    voters={'dual':['rule','tags'],'variety':[],'rule':['rule']}
    if policy!='original':
        for items in pairs:
            if all(pred[q][k]==pred[e['q']][k] for e in items for k in voters[policy]):
                eligible.append(tuple(e['i'] for e in items))
    ids={i for seq in [fallback,*eligible] for i in seq}
    return fallback,eligible,ids

def certify(policy,layout,metadata,id_to_group,open_code,rev,example=False):
    fallback,eligible,ids=layout
    m=defaultdict(list);known={}
    for i in sorted(ids):
        g=id_to_group[i];b=metadata[g]
        if b['bits']:m[g].append(i)
        else:
            assert b['k'] in (0,b['n'])
            known[i]=int(b['k']!=0)
    inc=sorted(m)
    costs=[metadata[b]['bits'] for b in inc]
    domains=[alternatives(metadata[b]['n'],metadata[b]['k'],len(m[b])) for b in inc]
    def response(pair,y):
        first,last=pair[::-1] if rev else pair
        return first,last,y[first],y[last]
    def state(x):
        y=known.copy()
        for j,(g,v) in enumerate(zip(inc,x,strict=True)):
            y.update(zip(m[g],domains[j][v][0],strict=True))
        return y
    def output(x):
        y=state(x)
        pair=next((z for z in eligible if y[z[0]]!=y[z[1]]),fallback)
        return response(pair,y)
    root,play,solve=plan(domains,costs,output)
    total=prod(map(len,domains))
    grid=list(product(*(range(len(z)) for z in domains)))
    assert len(grid)==total
    outcomes={i:output(i) for i in grid}
    assert (root[0] is not None)==(len(set(outcomes.values()))==1)
    def scan(access):
        store=known.copy();record=[]
        def request(i):
            if i not in store:
                b=id_to_group[i];g=inc.index(b);assert g not in record
                v=access(g);record.append(g)
                store.update(zip(m[b],domains[g][v][0],strict=True))
            return store[i]
        top=fallback
        for a,b in eligible:
            if request(a)!=request(b):
                top=(a,b);break
        for k in top:request(k)
        return response(top,store),record
    def replay(which,fetch):
        return scan(fetch) if which=='scan' else play(2 if which=='minimax' else 4,fetch)
    def charge(read):return sum(costs[g] for g in read)
    methods=['scan','minimax','average']
    report={};track={}
    for which in methods:
        max_cost=0;tot=0;wt=0
        for x,z in outcomes.items():
            decision,path=replay(which,lambda g:x[g])
            assert decision==z and len(path)==len(set(path))
            c=charge(path)
            w=prod(domains[j][v][1] for j,v in enumerate(x))
            max_cost=max(c,max_cost);tot+=c*w;wt+=w
        assert wt==root[-1] and max_cost>=root[1] and tot>=root[3]
        if which=='minimax':assert root[1]==max_cost
        if which=='average':assert root[3]==tot
        report[which]=dict(worst=max_cost,neutral=tot/wt)
    checked=(len(domains)<=3 and total<=150) or (example and len(domains)<=4 and total<=250)
    if checked:assert brute(domains,costs,outcomes)==(root[1],root[3])
    # The chosen algorithms are fixed above. Access each physical log only along the selected path.
    expected=None
    for which in methods:
        queried=[]
        def fetch(g):
            block=inc[g]
            assert block not in queried
            queried.append(block)
            got=open_code(block)
            v=tuple(got[i] for i in m[block])
            return next(idx for idx,(record,_) in enumerate(domains[g]) if record==v)
        ans,used=replay(which,fetch)
        assert expected is None or ans==expected
        expected=ans
        assert queried==[inc[g] for g in used]
        report[which].update(bits=charge(used),reads=len(used))
        track[which]=queried
    states=solve.cache_info().currsize
    solve.cache_clear()
    return dict(answer=list(expected),scores=report,trace=track,decidable=int(root[1]==0),distinct=len(set(outcomes.values())),
                vectors=total,multiplicity=root[-1],states=states,brute=int(checked),eligible=len(eligible),blocks=inc)

def summary(z,bank):
    names=list(z[0]['scores'])
    info={}
    for label in names:
        data=[v['scores'][label] for v in z]
        info[label]={k:sum(e[k] for e in data) for k in data[0]}
        info[label]['no_reads']=sum(e['reads']==0 for e in data)
        info[label]['max_bits']=max(e['bits'] for e in data)
        info[label]['p95']=float(np.quantile([e['bits'] for e in data],.95))
    pairs=[(a+'.'+mode,b+'.'+mode) for a,b in [('dual','original'),('dual','variety'),('dual','rule')] for mode in ['scan','minimax','average']]
    for code in ARMS:
        pairs.extend([(code+'.'+kind,t if t=='all' else code+'.'+t) for kind,t in
          [('minimax','scan'),('average','scan'),('average','minimax'),('scan','all'),('average','all')]])
    comp={k:paired(z,pairs,{q:x['cluster'] for q,x in bank.items()},k) for k in ('reads','bits','worst','neutral')}
    details={a:dict(resolved=sum(v['detail'][a]['decidable'] for v in z),vectors=sum(v['detail'][a]['vectors'] for v in z),
               states=sum(v['detail'][a]['states'] for v in z),brute=sum(v['detail'][a]['brute'] for v in z)) for a in ARMS}
    return dict(n=len(z),people=len({v['u'] for v in z}),clusters=len({v['cluster'] for v in z}),counts=info,
       workloads=details,paired=comp)

def cases(source,original,checks,replica,single,records,smoke):
    lookup=read(use(single,'mapping.json'))
    mat={e['q']:e for e in rows(use(source,'math.jsonl'))}
    bank={t:{k:dict(v,held=True) for k,v in mat.items() if v['held']==t} for t in (True,False)}
    archive={e['i']:e for e in rows(use(checks,'samples.jsonl'))}
    replica0={e['i']:e for e in rows(use(replica,'samples.jsonl')) if e['primary']}
    pools={e['i']:e['pool'] for e in rows(use(original,'samples.jsonl'))}
    raw=rows(use(records,'blocks.jsonl'))
    meta={b['g']:{k:b[k] for k in ('n','k','bits','t','u','g','ids')} for b in raw}
    assert all(i==b['g'] for i,b in enumerate(raw))
    index={j:b['g'] for b in raw for j in b['ids']}
    events,_,_,catalog,_=full_data(True)
    find=provider(bank[False],catalog)
    seq=rows(use(source,'samples.jsonl'))
    assert {z['i'] for z in seq}==set(archive)|set(replica0)
    if smoke:seq=[e for k in (False,True) for e in sorted((x for x in seq if (x['u']>420)==k),key=lambda t:h('budget'+str(t['i'])))[:12]]
    for k,x in enumerate(seq):
        u=x['u'];q=x['q'];i=x['i'];held=u>420
        local=events[(u-1)*199:u*199];rev=h('order'+str(i))%2
        g,pairs=choices(q,local,bank[held],catalog,x['t'])
        visible=[q]+[t['q'] for t in g]
        if not held:
            system,train=estimate(bank[False],catalog,find,visible)
            assert train==replica0[i]['training'] and visible[1:]==replica0[i]['candidates']
        else:
            system=lookup
            assert [t['i'] for t in g]==pools[i]
        view={a:{k:v[k] for k in ('rule','tags')} for a,v in system.items() if a in visible}
        active={index[t['i']] for t in g}
        assert all(meta[b]['t']<x['t'] and meta[b]['u']==u for b in active)
        def access(b):
            assert b in active
            return codec(raw[b])
        subset={b:meta[b] for b in active}
        scores={};details={}
        for arm,name in ARMS.items():
            layout=stable_rule(q,g,pairs,view,arm)
            trial=certify(arm,layout,subset,index,access,rev,smoke)
            z=archive[i]['choices'][name] if held else replica0[i]['choices'][arm]
            assert z['ids']+z['sign']==trial['answer']
            for key,row in trial.pop('scores').items():scores[arm+'.'+key]=row
            details[arm]=trial
        cost=sum(meta[b]['bits'] for b in active)
        scores['all']=dict(bits=cost,neutral=cost,worst=cost,reads=sum(meta[b]['bits']>0 for b in active))
        assert all(r['bits']<=r['worst']<=cost and r['reads']<=scores['all']['reads'] for r in scores.values())
        if k%50==0:print('certified',k+1,'of',len(seq),flush=True)
        yield dict(u=u,i=i,q=q,part=x['part'],qs=x['qs'],pool=visible[1:],cluster=x['cluster'],current=x['current'],
              detail=details,blocks=sorted(active),scores=scores)

def run(out,mode,source,original,checks,replica,single,records,prior=None):
    config=dict(plan=sha(ROOT/PLAN),files={k:sha(DIR/(k+'.py')) for k in
       ['read_budget','retrieval','replicate_retrieval','rerank','new_pairs','recoverability','assess']},
       inputs={z:sha(use(z,'samples.jsonl')) for z in [original,checks,replica,source,records]},
       codec=sha(use(records,'blocks.jsonl')),reader=sha(use(single,'mapping.json')),api=0)
    write(out/'settings.json',config)
    assert mode=='smoke' or (mode=='all' and config==read(use(prior,'settings.json')))
    vals=[]
    def stream():
        for z in cases(source,original,checks,replica,single,records,mode=='smoke'):
            vals.append(z)
            yield z
    lines(out/'samples.jsonl',stream())
    sizes=Counter('held' if v['u']>420 else 'train' for v in vals)
    assert sizes==({'held':12,'train':12} if mode=='smoke' else {'held':208,'train':491})
    if mode=='all':
        bank={e['q']:e for e in rows(use(source,'math.jsonl'))}
        for key in ('train','held','stage','dev'):
            sub=[r for r in vals if (r['u']<=420 if key=='train' else r['u']>420 if key=='held' else r['part']==key)]
            info=summary(sub,bank)
            write(out/(key+'.json'),info)
            print(key,len(sub),[(y,info['counts'][y]['bits']) for y in ['all','original.scan','dual.scan','dual.average','dual.minimax']],flush=True)
    write(out/'checks.json',dict(sizes=sizes,exact=4*len(vals),decisions=sum(len(x['detail']) for x in vals),
            brute=sum(w['brute'] for x in vals for w in x['detail'].values()),seed=SEED,api=0))
