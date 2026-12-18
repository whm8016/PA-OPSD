"""Independent invariants for the same-timestamp, evidence lookup and action experiments."""
from itertools import product,combinations
from pathlib import Path
import numpy as np
import pytest
from scripts.experiments.study_cards.step_state import (
    allocation,stream,totals,conditional,clock_features,recoverability as bits,panel,assess,read_tree,experience,
    coach,separate,lesson_score,action_score
)
from scripts.experiments.study_cards.step_state.io import rows,read,use

def simple():
    ev=[]
    for u in (1,2):
        for j,q in enumerate(('1','2','3','4','5','6')):
            ev.append(dict(u=u,i=len(ev),q=q,first=True,t=f'2021-01-0{1+j//2}T00:00:00'))
    y=np.array([1,0,0,1,0,1]*2)
    it={q:dict(tags=['math','shared',f'leaf{i%2}'],kind='single',body='aa'+q,cluster=q) for i,q in enumerate('123456')}
    return ev,y,it

def test_no_concurrent_updates():
    ev,y,it=simple()
    a,_=stream.chronology(ev,y,{1},it)
    y[[0,1,6,7]]=1-y[[0,1,6,7]]
    b,_=stream.chronology(ev,y,{1},it)
    assert np.array_equal(a[[0,1,6,7]],b[[0,1,6,7]])

def test_held_never_updates_peer():
    ev,y,it=simple()
    a,_=stream.chronology(ev,y,{1},it)
    y[6:]=0
    b,_=stream.chronology(ev,y,{1},it)
    assert np.array_equal(a[:6],b[:6])
    assert np.array_equal(a[6:,:8],b[6:,:8])
    assert a[8,8]!=b[8,8]

def test_order_invariance():
    ev,y,it=simple()
    a,_=stream.chronology(ev,y,{1},it)
    b,_=stream.chronology(list(reversed(ev)),y,{1},it)
    assert np.array_equal(a,b)
    assert len(stream.COL)==len(set(stream.COL))
    assert 'leaf_gap' not in totals.COLS

def test_total_known_before_update():
    ev,y,it=simple()
    ts=np.array([stream.day(e['t']) for e in ev[:6]])
    z=np.linspace(-3,2,6)
    a=totals.posterior(ts,z,y[:6])
    b=totals.posterior(ts,z,np.array([0,1,1,0,1,0]))
    assert np.allclose(a,b,rtol=0,atol=1e-12)
    after=totals.posterior(ts,z,np.array([1,0,1,1,0,0]))
    assert np.allclose(a[:4],after[:4]) and abs(a[4,0]-after[4,0])>1.e-4

def test_current_clock_toggle():
    ev,y,it=simple()
    p=dict(u=1,current='6',time=ev[5]['t'])
    f=lambda mode:clock_features.history(p,ev[:6],it,y,mode)
    for mode in ['Clock','E','S','Visit']:
        a=f(mode)
        y[4:6]=1-y[4:6]
        assert a==f(mode)
    a=f('O')
    y[4:6]=0
    assert a!=f('O')

def test_history_clock_direction():
    ev,y,it=simple()
    p=dict(u=1,current='6',time=ev[5]['t'])
    gap=lambda mode:clock_features.history(p,ev[:6],it,y,mode)[1][3]
    assert gap('O')==0 and gap('Visit')==gap('E')==1

def test_exact_set_loss():
    assert conditional.test_formula()['reference']<1e-10
    w=np.array([1,0,1,0],bool)
    np.testing.assert_allclose(conditional.loss(np.full((4,5),.3),w),np.log(6.))

def test_inclusion_and_redraw():
    rng=np.random.default_rng(18)
    p=np.array([.1,.7,.4])
    pi,z=allocation.conditional(p,1,rng,100)
    odds=p/(1-p)
    np.testing.assert_allclose(pi,odds/odds.sum())
    assert np.all(z.sum(1)==1)
    assert pi[1]>pi[0]

def test_no_batch_effect_on_same_batch_residuals():
    ev,y,it=simple()
    sim=allocation.encode(it,{})
    a=allocation.person(ev[:6],np.full(12,.7),y,sim,42)
    y[2:4]=1-y[2:4]
    b=allocation.person(ev[:6],np.full(12,.7),y,sim,42)
    assert np.array_equal(a[2][:4],b[2][:4])
    assert np.any(a[2][4:,0]!=b[2][4:,0])
    assert np.array_equal(a[2][:,1:],b[2][:,1:])

@pytest.mark.parametrize('n',range(1,11))
def test_rank_roundtrip(n):
    seen=set()
    for vec in product([0,1],repeat=n):
        j=bits.rank_bits(vec)
        k=sum(vec)
        assert (k,j) not in seen
        seen.add((k,j))
        assert tuple(bits.unrank(n,k,j))==vec

def test_common_batch_feasibility():
    b=dict(n=3,k=1,g=11)
    assert bits.feasible([b,b],[1,1])==0
    assert bits.feasible([b,b],[1,0])==1
    assert bits.feasible([b,b],[0,0])==1
    assert bits.feasible([b,dict(b,g=12)],[0,0])==4

def test_all_prefixes():
    rng=np.random.default_rng(32)
    z=rng.normal(size=(13,3))
    t=z-np.log(np.exp(z).sum(1,keepdims=True))
    p=np.exp(read_tree.logprob(t))
    assert np.isclose(p.sum(),1.)
    for i,v in enumerate(read_tree.PATHS):
        assert np.array_equal(read_tree.encoded(read_tree.code(v)),v)
        assert np.isclose(np.exp(t[read_tree.prefix(v),v].sum()),p[i])
    assert np.array_equal(assess.SYMMETRY[assess.SYMMETRY],np.arange(27))

def test_uniform_counterfactual():
    t=np.full((13,3),-np.log(3.))
    e=lesson_score.expectation(t,t,[2,1,1])
    assert e['wrong_link_cost']==0
    np.testing.assert_allclose(e['ideal'],e['expected'])
    assert np.max(np.abs(e['kl']))==0

def test_projection():
    assert separate.project('121',[1,0])=='112'
    assert separate.project('000',[1,0])=='000'
    assert separate.action('2',['2','3'],[0,0])=='220'
    d=assess.evaluate('210',[1,0],['211','210'])
    assert not d['both'] and d['wrongfact'] and d['invented'] and d['mislink']

def test_checked_rules_never_remove_reference_label():
    for x in coach.annotated('actions02'):
        for cue in experience.CUES:
            assert experience.evidence(x,cue,x['code'])==[]
    assert not (set(read(use('actions02','checks.json'))['train'])&set(read(use('actions02','checks.json'))['test']))

def test_no_gold_in_public_and_weak_prompts():
    x=coach.annotated('actions02')[0]
    for arm in ['teacher','public','swap']:
        assert coach.chat(x,0,arm)==coach.chat(dict(x,code='222'),0,arm)
    for side in (False,True):
        assert coach.chat(x,side,'public')==coach.chat(dict(x,eq=None,rel=None),side,'public')

def test_external_evidence_order_and_time():
    ev,y,people,it,qm=stream.full_data(True)
    groups={}
    for x in coach.annotated('actions02'):
        assert all(ev[j]['t']<x['t'] and ev[j]['u']==x['u'] for j in x['old'])
        assert x['correct']==[y[j] for j in x['old']]
        groups.setdefault(x['part'],set()).add(x['u'])
        if not x['current']:assert not y[x['i']]
    assert all(not x&y for x,y in combinations(groups.values(),2))

def test_last_label_held_and_train_intervals():
    for ref in ['wide01','confirm01']:
        data=rows(use(ref,'samples.jsonl'))
        for fold in data:
            assert not set(fold['held'])&set(fold['train']) and max(fold['train'])<=420
    for name in ['budget01','budget_ext01']:
        assert read(use(name,'verified.json'))['maxerr']<1e-9

def test_rule_lengths_and_denials():
    tok=coach.Tokenizer.from_file(str(coach.TOKEN))
    z=experience.hints(tok)
    for x in coach.annotated('actions02'):
        if x['part']=='validate':
            for rev in (0,1):
                g=experience.compile_tasks(tok,x,rev,experience.CUES,z)
                assert len(g)==10 and g[0]['arm']=='public'
                for j in range(2,10,2):
                    assert len(g[j]['ids'])==len(g[j+1]['ids'])

def test_flip_labels():
    from scripts.experiments.study_cards.step_state import flips
    records=[]
    for i,ys in enumerate(product((0,1),repeat=2)):
        y=separate.action('1',['1','3'],ys)
        records.append(dict(i=i,correct=ys,code=y,group=0,out={'test':[y,y]}))
    edges=flips.build(records)
    assert len(edges)==4 and sum(e['active'] for e in edges)==2
    assert all(e['stats']['test'][2]==e['active'] for e in edges)
    assert all(e['stats']['test'][4] for e in edges)

def test_recover_real_history():
    a=read(use('recovery_bits01','verified.json'))
    assert a['recovered']==133134 and a['stats']['alltest']['actions']['ambiguous']==40
    cases=rows(use('current_facts01','samples.jsonl'))
    assert len(cases)==280
    for x in cases:
        for k in ('leaf','overlap','math'):
            s=x[k]
            assert s['lo']<=s['real_win']<=s['hi']
            assert all(e['t']<x['t'] and e['q']!=x['q'] for e in s['first'])

def test_neural_runs_are_causal():
    for f in ('nn01','nn_ext01'):
        z=read(use(f,'checks.json'))
        assert z['worst_time']==0 and z['worst_order']<2e-5 and z['worst_derivative']<1e-6

def test_legality_of_tree():
    # All mass is on (2,1,0), and the reversed view has all mass on (2,0,1).
    target='210';sample=dict(i=1,code=target,correct=[1,1])
    model={}
    for rev in (0,1):
        s=read_tree.order(target,rev);y=np.array(read_tree.encoded(s))
        z=np.zeros((13,3));z[read_tree.prefix(y),y]=9.
        log=z-np.log(np.exp(z).sum(1,keepdims=True))
        trace=[[0.,0.,0.,.99,float(k+15)] for k in map(int,s)]
        for u,c in zip(trace,y):u[c]=9.
        direct=dict(tokens=[15+int(k) for k in s],trace=trace,action=s)
        model[1,rev,'public']=dict(log=log,greedy=s,tree_code=s,direct=direct)
    out,extra=assess.model_action(sample,model)
    assert all(v==[target,target] for v in out.values()) and extra['nll']<.01

def test_logit_envelopes_exact_small():
    from scripts.experiments.study_cards.step_state import envelope
    assert envelope.small()==60
    for a,b in [(.05,.9),(.15,.25),(.75,.80),(.48,.48),(.01,.00001+.01)]:
        c=envelope.center(a,b)
        assert a<=c<=b and abs(envelope.kl(a,c)-envelope.kl(b,c))<1e-8
        grid=np.linspace(a,b,501)
        assert envelope.kl(a,c)<=np.minimum(1e10,np.min(np.maximum(envelope.kl(a,grid),envelope.kl(b,grid))))+1.e-9

def test_partial_likelihoods_independent_constructions():
    from scripts.experiments.study_cards.step_state import identify,witness
    assert identify.brute()==sum((i+1)**2 for i in range(11))
    assert witness.verify_small()==7
    s=read(use('env_replay01','verified.json'))
    assert s['pairs']==1380 and s['worst']<1.e-8
    for mode in ['env_train01','env_ext01']:
        r=read(use(mode,'verified.json'))
        assert r['worst']<1e-8 and r['preserved']<1.e-10
    assert read(use('cert01','checks.json'))['fixed']==238

def test_probability_cost_from_same_student():
    a=rows(use('joint01','samples.jsonl'))
    g=[e['math'] for e in a if e.get('math',{}).get('witness')]
    assert len(g)==21
    for x in g:
        assert x['action']!=x['possible'] and x['action'][0]==x['possible'][0]
    z=rows(use('id_score01','samples.jsonl'))
    assert all(r['E']['answer']==r['E']['recent']['answer']==r['E']['early']['answer'] for r in z)

def test_keep_any_already_predicted_pair():
    for x in rows(use('replication01','samples.jsonl')):
        assert not set(x['training'])&set(x['candidates']+[x['q']])
        if x['scores']['original']['used']:
            assert x['scores']['retain']['used'] and not x['scores']['retain']['replaced']
    assert len(rows(use('choose01','cases.jsonl')))==109

def test_position_selective_distribution():
    from scripts.experiments.study_cards.step_state import locality
    from scipy.special import log_softmax
    rng=np.random.default_rng(12)
    a,b=[log_softmax(rng.normal(size=(13,3)),axis=1) for _ in range(2)]
    for h,k in product([True,False],repeat=2):
        g=locality.combine(a,b,[False,h,k])
        assert np.array_equal(g[0],a[0])
        assert np.array_equal(g[1:4],(b if h else a)[1:4])
        assert np.array_equal(g[4:],(b if k else a)[4:])
    assert len(rows(use('locality01','samples.jsonl')))==30

def test_prefix_condition_alternatives():
    for sample in rows(use('locin01','samples.jsonl')):
        assert sample['label'][0] in '123'
        for mask,y in zip(sample['forbid'][1:],sample['label'][1:]):
            assert not mask[int(y)]
            assert any(mask)==(y=='0')
        assert len(sample['note']['ids'])==len(sample['blank']['ids'])
    for test in ('eshort_ok01','lok01'):
        m=read(use(test,'verified.json'))
        assert m['passed'] and m['shift_check']<1.
        for r in m['arms'].values():
            assert r['teacher_delta']==0 and r['update']['products']==196
            assert all(z['error']<1e-6 for z in r['grad'].values())

def test_impossible_citation_becomes_unknown():
    from scripts.experiments.study_cards.step_state import twin
    lookup=read(use('single01','mapping.json'))
    examples=[r for r in rows(use('recovery_bits01','samples.jsonl')) if r['u']>420]
    n=0
    for e in examples:
        outs={}
        for c in lookup[e['q']]:
            a,b,d=[lookup[q][c] for q in e['qs']]
            outs[c]=[separate.action(a,[b,d],e['correct'])]*2
        z=twin.independent(lookup,e,{'out':outs})
        assert z['oracle.retrieved']['actual']==e['code']
        n+=z['oracle.total']['unknown']
    assert n==40

def test_block_access_dp_against_unmemoized_partitions():
    from scripts.experiments.study_cards.step_state import read_budget as rb
    from math import comb
    rng=np.random.default_rng(319)
    for r in range(1,4):
        for n in range(7):
            domain=[rb.alternatives(5,1+int(rng.integers(4)),1+int(rng.integers(2))) for i in range(r)]
            costs=[int(rng.integers(1,5)) for i in range(r)]
            grid=list(product(*(range(len(y)) for y in domain)))
            choices={x:int(rng.integers(1+n%4)) for x in grid}
            u,p,f=rb.plan(domain,costs,choices.__getitem__)
            mx,ex=rb.brute(domain,costs,choices)
            assert (u[1],u[3])==(mx,ex)
            for x in grid:
                assert p(2,x.__getitem__)[0]==p(4,x.__getitem__)[0]==choices[x]
            f.cache_clear()
    for n in range(1,7):
        for k in range(n+1):
            for m in range(1,n+1):
                a=dict(rb.alternatives(n,k,m))
                b={}
                for x in product([0,1],repeat=n):
                    if sum(x)==k:b[x[:m]]=b.get(x[:m],0)+1
                assert a==b and sum(a.values())==comb(n,k)

def test_decision_tree_branches_only_on_queried_facts():
    from scripts.experiments.study_cards.step_state import read_budget as rb
    ds=[rb.alternatives(7,1,1),rb.alternatives(4,2,1),rb.alternatives(3,1,1)]
    # Third block is irrelevant. Second record is requested only on one branch.
    fx=lambda z: z[0] and z[1]
    root,play,cache=rb.plan(ds,[3,3,2],fx)
    assert root[1]==6 and root[3]/root[5]==(3*7+3)/7
    def do_not_open(b):
        assert b==0
        return 0
    assert play(4,do_not_open)==(0,[0])
    assert play(4,[1,1,0].__getitem__)==(1,[0,1])
    cache.cache_clear()

def test_full_experiment_has_signed_gradient_and_parent_evidence():
    a=read(use('training01','checks.json'))
    assert a['total']==1512 and a['teacher']==0 and a['max_error']<2e-6
    for source in ('ce','kl'):
        assert all(x==a[source]['token_count']//3 for x in a[source]['nonzero'])
    for v in rows(use('training01','samples.jsonl')):
        assert v['end']!=v['start']
        if v['generation']==2:assert v['start']==a['parents'][str(v['seed'])]
    assert all(x['shift_check']==0 for x in [read(use(k,'verified.json')) for k in ('verify_short01','eshort_ok01','lok01')])
