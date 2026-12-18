"""Freeze A and B, including the unobserved B anchors. No prediction enters the features."""
from common import *
from collections import Counter,defaultdict
from itertools import chain,groupby

def run(out):
    assert disk()>2*2**30
    heads={'budget01':'a649e6b1bf8acf40','budget_ext01':'9f0f889ecbcd1f31',
           'direct_train01':'86af018e658894b6','direct_public01':'9fd561b500051355'}
    dirs=[SRC/'inventory01',SRC/'replica01']
    files=[d/(k+'.jsonl') for d in dirs for k in ('events','samples','labels','items')]
    predictions={k:(SRC if k.startswith('budget') else BASE)/k/'predictions.jsonl' for k in heads}
    for k,p in predictions.items():assert sha(p).startswith(heads[k]),p
    files+=list(predictions.values())+[BASE/'direct_public01/samples.jsonl',BASE/'bridge02/samples.jsonl',BASE/'routes01/items.jsonl',
            BASE/'routes01/edges.jsonl',SRC/'algebra02/qmatrix.jsonl',SRC/'algebra02/samples.jsonl',DOC/'第一轮对照.md']
    hashes=sign(out,files)
    for p,digest in read(BASE/'bridge02/config.json')['inputs'].items():checkfile(Path(p),digest)
    for k,v in read(BASE/'direct_check01/config.json')['inputs'].items():
        if k.startswith(('error_followup','step_state')):checkfile(OLD/k,v)
    def both(s):return list(chain.from_iterable(rows(d/(s+'.jsonl')) for d in dirs))
    people,ev,lab=map(both,('samples','events','labels'))
    assert len(people)==len({p['id'].split('||')[0] for p in people})==700 and len(ev)==len(lab)==139300
    assert [p['u'] for p in people]==list(range(1,701))
    assert all((p['user_fold']<5 if p['u']<=420 else p['user_fold']==(5 if p['u']<=560 else 6)) for p in people)
    cat={x['q']:x for x in rows(BASE/'routes01/items.jsonl')}
    full={x['q']:x for x in rows(SRC/'replica01/items.jsonl')}
    qold={x['q']:x for x in rows(SRC/'algebra02/qmatrix.jsonl')}
    qmeta={x['q']:x for x in rows(SRC/'algebra02/samples.jsonl') if x['active'] and not x['aux']}
    assert len(cat)==7652 and len(full)==5910 and len(qold)==253 and set(qold)==set(qmeta)
    assert qold=={q:r['math'] for q,r in cat.items() if r['math']}
    assert len({p for x in cat.values() for p in x['paths']})==1235
    assert sum(len(x['paths']) for x in cat.values())==10312
    for q,x in full.items():
        a=cat[q];assert a['last']==x['tags'][-1] and a['cluster']==x['cluster']
        assert list(dict.fromkeys(s for p in a['paths'] for s in p.split(' > ')[1:]))==x['tags']
    def item(q):
        v=cat[q];s=full[q]
        return dict(q=q,body=s['body'],tags=s['tags'],kind=s['kind'],cluster=s['cluster'],image=v['image'],
                    paths=v['paths'],leaves=v['leaves'],last=v['last'],math=v['math'],partial=qmeta.get(q,{}).get('partial',False))
    lines(out/'bank.jsonl',map(item,sorted(full,key=int)))
    lines(out/'people.jsonl',(dict(u=x['u'],sample_id=x['id'],q=x['current'],t=x['time'],split=split(x['u']),fold=x['user_fold']) for x in people))
    new=[];targets=[];seen=set();seen_t={};ties=0
    for i,(x,z) in enumerate(zip(ev,lab,strict=True)):
        u=x['u'];p=people[u-1];q=x['q'];t=x['t']
        assert x['i']==z['i']==i==(u-1)*199+x['pos']-1
        assert z['y'] in (0,1) and x['first']==((u,q) not in seen)
        assert seen_t.get(u,'')<=t<=p['time'];seen.add((u,q));seen_t[u]=t
        if t==p['time']:ties+=1
        row={k:x[k] for k in ('i','u','q','pos','t','first')}
        row.update(cluster=full[q]['cluster'],split=split(u),fold=p['user_fold'])
        new.append(row);targets.append(dict(i=i,miss=1-z['y'],reveal=t))
    lines(out/'events.jsonl',new)
    lines(out/'outcomes_A.jsonl',targets)
    def key(i):
        s=new[i];return dict(**s,sample_id=people[s['u']-1]['id'],cutoff=s['t'])
    A=[e['i'] for e in new if e['first'] and e['t'][:7] in MONTHS]
    base={r['i']:r for k,p in predictions.items() if k.startswith('budget') for r in rows(p)}
    assert set(A)==set(base) and len(A)==78280
    for i in A:
        s=base[i];x=new[i]
        assert all(s[j]==x[j] for j in ['i','u','q','t','pos','first','cluster'])
        assert s['y']==lab[i]['y'] and s['fold']==x['t'][:7]+'_'+str(min(x['fold'],5))
    del base
    lines(out/'A.jsonl',map(key,A))
    # B match independently on first time of a cluster. Date-prewindow anchors are training only.
    archive={x['i']:x for x in rows(BASE/'direct_public01/samples.jsonl')}
    B={};start=set()
    for u,g in groupby(new,key=lambda e:e['u']):
        hist=list(g);first={}
        for e in hist:first.setdefault(e['cluster'],e['t'])
        by=defaultdict(list)
        for r in sorted(hist,key=lambda x:(x['t'],int(x['q']),x['i'])):
            if r['first']:by[full[r['q']]['tags'][-1]].append(r)
        for tag,ordered in by.items():
            for r in ordered:
                i=r['i'];m=r['t'][:7];pre=m<MONTHS[0];K=(u,tag,pre)
                if K in start or lab[i]['y'] or (pre and u>420) or (not pre and m not in MONTHS):continue
                start.add(K)
                qnext=next((x for x in ordered if x['t']>r['t'] and first[x['cluster']]==x['t']),None)
                a=archive[i];assert all(a[k]==r[k] for k in ['u','q','t','cluster']) and a['tag']==tag
                assert (qnext is None)==('next_i' not in a)
                label=dict(i=i,observed=qnext is not None)
                if qnext:
                    j=qnext['i']
                    assert all(a['next_'+k]==qnext[k] for k in ('i','q','t','cluster'))
                    assert a['missed']==1-lab[j]['y'] and qnext['cluster']!=r['cluster']
                    label.update(next_i=j,miss=a['missed'],reveal=qnext['t'],cluster=qnext['cluster'])
                B[i]=label
    assert set(B)==set(archive)
    b=[i for i in sorted(B) if new[i]['t'][:7] in MONTHS]
    observed=[i for i in b if B[i]['observed']]
    old={r['i']:r for k,p in predictions.items() if k.startswith('direct') for r in rows(p)}
    bridge={r['i']:r for r in rows(BASE/'bridge02/samples.jsonl')}
    assert len(observed)==4379 and set(observed)==set(old)==set(bridge)
    assert len({B[i]['next_i'] for i in observed})==len(observed)
    for i in observed:
        z=B[i];a=old[i]
        assert all(a[k]==new[i][k]==bridge[i][k] for k in ('i','u','q','t'))
        assert z['next_i']==a['next_i']==bridge[i]['next_i'] and z['miss']==a['missed']==1-bridge[i]['y']
    lines(out/'B.jsonl',map(key,b))
    lines(out/'B_fit_pool.jsonl',map(key,sorted(B)))
    lines(out/'outcomes_B.jsonl',(B[i] for i in sorted(B)))
    cells=[]
    for f in range(6):
        fit=[p['u'] for p in people if p['u']<=420 and p['user_fold']!=f]
        held=[p['u'] for p in people if min(p['user_fold'],5)==f]
        assert not set(fit)&set(held)
        cells.append(dict(fold=f,fit=fit,test=held))
    lines(out/'folds.jsonl',cells)
    counts={}
    for label,idx in [('A',A),('B_all',b),('B',observed)]:
        counts[label]={}
        for sp in SPLITS:
            ids=[i for i in idx if new[i]['split']==sp]
            counts[label][sp]=dict(n=len(ids),people=len({new[i]['u'] for i in ids}),coded=sum(new[i]['q'] in qold for i in ids))
    assert [[s['n'] for s in sub.values()] for sub in counts.values()]==[[49096,14952,14232],[7144,2395,2090],[2647,914,818]]
    save(out/'verified.json',dict(people=len(people),events=len(new),first=sum(x['first'] for x in new),same_as_current=ties,
            archive='A/B membership, targets, IDs, timestamps, B first unseen cluster and bridge checked',counts=counts,
            roots=sorted(CONTENT),partial=sorted(q for q,x in qmeta.items() if x['partial']),fit_pool=len(B)))
    print(counts)
