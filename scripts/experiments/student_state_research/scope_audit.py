"""Descriptive agreement only. Claims of independent human validation are expressly excluded."""
from common import *
from collections import Counter,defaultdict
from itertools import combinations
def run(out,new='catalogue02',orig='catalogue01',keys='keys02'):
    current=source(new);prior=source(orig)
    bank={v['question_id']:v for v in rows(current/'items.jsonl')}
    orig={v['question_id']:v for v in rows(prior/'items.jsonl')}
    cal=source('item_review01')/'training_only.jsonl'
    verified=source(keys)/'training_only.jsonl'
    oldfile=SRC/'algebra02/samples.jsonl'
    sign(out,[current/'items.jsonl',prior/'items.jsonl',cal,verified,oldfile,source('shortlist01')/'samples.jsonl'])
    old={r['q']:r for r in rows(oldfile) if r['active'] and not r['aux']}
    checks={v['q']:v for v in rows(verified)};holds={v['q']:v for v in rows(cal)}
    listed={r['q'] for r in rows(source('shortlist01')/'samples.jsonl')}
    set0={q for q,v in orig.items() if v['math']};set1={q for q,v in bank.items() if v['math']}
    compact=set1&set(old);omitted=set(old)-set1
    assert len(compact)==183 and len(old)==253 and len(set1)==683
    assert set1-set0=={'7428','7429'} and set0-set1=={'4381','1496'}
    assert all(checks[q]['verified'] is True for q in set1&set(checks))
    bycluster=defaultdict(list)
    for r in checks.values():bycluster[r['cluster']].append(int(r['verified']))
    sizes=np.array([len(a) for a in bycluster.values()])
    n=sum(map(sum,bycluster.values()))
    assert n==477
    rnd=np.random.default_rng(SEED);N=len(sizes)
    weights=rnd.multinomial(N,np.ones(N)/N,size=5000)
    boot=(weights@np.array([sum(x) for x in bycluster.values()]))/(weights@sizes)
    bridge={'A':'分配','S':'和','H':'和','T':'和','D':'差','F':'带余除法','G':'年龄','M':'年龄','W':'和'}
    matched=[]
    for q in sorted(set1&set(holds),key=int):
        v=bank[q]['math'];r=holds[q]
        matched.append(dict(q=q,coarse_equal=bridge[v['op']]==r['relation'],length_equal=len(v['sought'])==len(r['answers']),
                          value_equal=checks[q]['hold'] is True))
    transformations=Counter();by=Counter()
    pairs=[]
    for q in sorted(compact,key=int):transformations[old[q]['operation']+'→'+bank[q]['math']['op']]+=1
    for x,y in combinations(sorted(compact,key=int),2):
        if bank[x]['cluster']==bank[y]['cluster']:continue
        a,b=old[x],old[y];r,s=bank[x]['math'],bank[y]['math']
        if a.get('partial') or b.get('partial') or a['goal']=='many' or b['goal']=='many':continue
        if not r['goal_key'] or not s['goal_key']:continue
        same_old=all(a[k]==b[k] for k in ('operation','condition','goal'))
        if r['op']!=s['op']:label='different_operation'
        elif r['condition']!=s['condition']:label='different_condition'
        elif r['goal_key']!=s['goal_key']:label='different_role'
        else:label='same'
        by[('old_same' if same_old else 'old_not')+'_'+label]+=1
        if same_old or label=='same':
            pairs.append(dict(left=x,right=y,legacy_same=same_old,comparison=label))
    assert all(not old[q]['partial'] for q in compact)
    missing={'outside':len(omitted-listed),'abstain':len(omitted&listed),'partial_old':sum(bool(old[q]['partial']) for q in omitted)}
    scope=Counter(x['scope'] for x in rows(BASE/'routes01/items.jsonl') if x['q'] in set1)
    assert set0&set(checks)==set(checks)
    summary=dict(checked=len(checks),confirmed=n,original_cluster_ci=np.quantile(boot,[.025,.975]),original_mismatch=sorted(set0-set1),
       visible=scope,original_new_overlap=len(compact),new_only=len(set1)-len(compact),old_only=missing,transitions=transformations,
       pair_counts=by,coarse=dict(n=len(matched),**{k:sum(v[k] for v in matched) for k in ['coarse_equal','length_equal','value_equal']}),
       scope='Agreement of two readings by one reviewer. Original check before abstentions. Pairs are not independent outcomes.')
    lines(out/'samples.jsonl',pairs);lines(out/'pilot_comparison.jsonl',matched);save(out/'summary.json',summary);print(summary)
