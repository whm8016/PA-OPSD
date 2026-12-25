"""CPU checks. No GPU, API or file writes to archived runs."""
from pathlib import Path
import pytest
import torch
from scripts.experiments.core26 import rows,read,sha,S,R,card,qid,header,engine,prompt,EOS
from scripts.experiments.core26.plan import DATA,AUD,SPECS,verify
from scripts.experiments.core26.learn import ce_value,target,check_ce
from scripts.experiments.main24.learn import forward_kl,check_logits_grad
from scripts.experiments.core26.stats import paired
from scripts.experiments.core26.execute import cohort
from scripts.experiments.dk_teacher128.evidence import date

def test_panel():
    plan=verify()
    assert len(plan['fit'])==128 and len(plan['dev'])==140
    a=rows(AUD/'audit.jsonl')
    assert sum(x['demo_valid'] for x in a)==115 and sum(x['located'] for x in a)==82
    assert sum(bool(x['correction']) for x in a)==29 and sum(x['raw_fix']=='ok' for x in a)==90
    assert sum(x['demo_route']=='D' for x in a)==12
    assert sum(x['first_decision']=='M' for x in a)==6
    for x in rows(DATA/'dev.jsonl')+rows(DATA/'fit.jsonl'):
        assert all(date(old)<date(header(x)) for old in card(x)['可引用历史'])
        assert '旧稿复核' not in x['public'][1]['content'] and '可参考的引导问题' not in x['public'][1]['content']
    assert all(not any(old.startswith('['+qid(x)+']') for old in card(x)['可引用历史']) for x in rows(DATA/'dev.jsonl'))

def test_replay():
    import re
    fit=rows(DATA/'fit.jsonl')
    for x,y,z in zip(fit,rows(DATA/'p0.jsonl'),rows(DATA/'ledger.jsonl'),strict=True):
        assert x['id']==y['id']==z['id'] and x['public']==y['public'] and x['teacher']==y['teacher']
        assert x['teacher'][1]['content'].startswith(x['public'][1]['content'])
        assert x['extra']==y['variants']['E']
        assert x['full'][-1]==EOS and engine().decode(x['full'][:-1])==z['text']
        assert not re.search(r'\[\d+\]|题号|第\d+题',z['text']+z['first'])
        if x['kind']=='X':
            assert not x['extra'] and target(x,'first')==target(x,'full')
        else:
            g,keep=target(x,'first')
            assert x['extra'] and g==y['pre']+y['good'] and keep==[0]*len(y['pre'])+[1]*len(y['good']) and EOS not in g
            assert any(a!=b for a,b in zip(y['good'],y['bad']))
    assert sum(sum(target(x,'first')[1]) for x in fit)==8658
    assert sum(sum(target(x,'full')[1]) for x in fit)==10059
    assert all(len(cohort(k,True)['fit'])==4 for k in list(SPECS)[2:])

@pytest.mark.parametrize("weight",[.5,1.])
def test_ce(weight):
    torch.manual_seed(42)
    z=torch.randn(12,15,requires_grad=True)
    m=[0]*3+[1]*9
    labels=torch.randint(0,15,(12,))
    value=ce_value(z,labels,m)
    assert torch.allclose(value,torch.nn.functional.cross_entropy(z[3:],labels[3:]))
    (value*weight/4).backward()
    err,grad=check_ce(z,labels,m,4,weight)
    assert max(grad[:3])==0 and min(grad[3:])>0 and err<.00001
    with pytest.raises(AssertionError):check_ce(z,labels,m,4,1.5-weight)

def test_kl():
    a=torch.tensor([[1.,0.,0.]]*12,requires_grad=True)
    b=torch.tensor([[0.,1.,0.]]*12,requires_grad=True)
    value=forward_kl(a,b)
    (value/8).backward()
    assert b.grad is None and a.grad is not None and torch.allclose(a.grad[0],a.grad[-1])
    assert torch.allclose(a.grad,(a.softmax(-1)-b.softmax(-1))/(8*12),atol=1e-7)
    assert check_logits_grad(a,4,0,12,teacher=b)<1e-5
    a.grad[:8]*=3
    with pytest.raises(AssertionError):check_logits_grad(a,4,0,12,teacher=b)

def test_bootstrap():
    a=paired(['a','a','b'],[1,0,0],[0,0,1])
    assert a['groups']==2 and a['delta']==0 and a['plus']==a['minus']==a['tie']==1
    assert a['low']==-1 and a['high']==.5

def test_probe_unchanged_and_positive():
    from scripts.experiments.core26.probe import gate
    from scripts.experiments.core26.execute import attest
    v=attest(R/'p0_full01');assert v['steps']==0 and v['init']==v['final'] and v['active']==29
    assert gate()
    ms=rows(R/'probe01/rows.jsonl')
    assert sum(x['var']['E']['margin']>x['var']['A']['margin'] for x in ms)==27
    assert sum(x['var']['E']['margin']>x['var']['B']['margin'] for x in ms)==22
    assert sum(x['var']['E']['margin']>0 for x in ms)==0
    assert sum(x['var']['F']['margin']>0 for x in ms)==23

def test_history_all_cases():
    from scripts.experiments.core26.readout import public,detail
    arc=public();assert len(arc)==140
    reply=rows(R/'b0_full01/result/responses.jsonl')
    data=[detail(i,'b0',x,ev,a) for i,((x,ev),a) in enumerate(zip(arc,reply,strict=True),1)]
    assert all(not e['later'] for x,e in arc)
    assert [sum(bool(x[k]) for x in data) for k in ['n','any_bracket','outside','recoverable','never','tied']]==[103,104,16,1,14,1]
    assert sum(x['image'] for x in data)==54

def test_new_math_and_mask():
    from scripts.experiments.core26.math_check import arith,rubric
    assert len(arith())==50 and len(rubric())==63
    assert sha(S/'dev_math.tsv')==read(R/'math01/verified.json')['definitions']
    assert all('dev_math.tsv' not in read(p)['sha'] for p in R.glob('*/payload/bind.json'))

def test_marks_invariants(tmp_path):
    from scripts.experiments.core26.rating import parse
    d=[dict(i=1,answers=['误写3+4=6','请先想想'],image=False)]
    p=tmp_path/'part01.tsv'
    p.write_text('1\tMa W\ta「3+4=6」应为7\n',encoding='utf8')
    assert parse(tmp_path,d,False)[1][0]==['Ma','W']
    for value in ('Ma W\ta「3+4=8」','M W\ta「3+4=6」','I W\t题面无图','P\t少一个'):
        p.write_text('1\t'+value+'\n',encoding='utf8')
        with pytest.raises(AssertionError):parse(tmp_path,d,False)

def test_actual_equal_kl_and_same_rollout():
    v=read(R/'short_check01/verified.json')
    assert v['active']==3 and v['matched']==4 and v['mode']=='short'
    a={k:rows(R/(k+'_short01')/'result/rollouts.jsonl') for k in ('b2','b4','b5','b6')}
    for i in range(4):
        assert len({tuple(y[i]['tokens']) for y in a.values()})==1
        assert a['b2'][i]['kl']==a['b4'][i]['kl']
        assert a['b5'][i]['kl']==a['b6'][i]['kl']
        assert (a['b4'][i]['teacher']!=a['b6'][i]['teacher'])==(i<3)
    for t in rows(R/'short_check01/tech.jsonl'):
        assert t['ce_err']<.012 and t['kl_err']<.012 and t['mindelta']>0 and t['teacher_unchanged']

def test_grade_fails_closed(tmp_path,monkeypatch):
    from scripts.experiments.core26 import grading
    from scripts.experiments.core26 import dump
    monkeypatch.setattr(grading,'R',tmp_path)
    (tmp_path/'plan.json').write_text('test')
    d=tmp_path/'dry';d.mkdir()
    dump(d/'verified.json',dict(needed=900))
    with pytest.raises(FileNotFoundError):grading.authorize(d)
    dump(tmp_path/'content_budget.json',dict(dry=sha(d/'verified.json'),plan=sha(tmp_path/'plan.json'),
        needed=900,prior_task_calls=50,limit=951,retries=51,ceiling=1000,specific_consent=False))
    with pytest.raises(AssertionError):grading.authorize(d)

def test_grade_circuit(tmp_path,monkeypatch):
    from scripts.experiments.core26 import grading
    monkeypatch.setattr(grading,'CALLS',tmp_path)
    monkeypatch.setattr(grading.engine,'last',lambda j,c:dict(scores=None))
    tasks=[]
    def fake(x):
        tasks.append(x)
    with grading.CheckedPool(5) as pool:
        with pytest.raises(RuntimeError):
            list(pool.map(fake,range(15)))
    assert sorted(tasks)==list(range(6))

def test_offline_matches():
    v=read(R/'dry05/verified.json');assert v['matched']==176 and v['needed']==104 and v['api']==0
    assert v['archived']=={'b0':133,'raw':43}
    m=read(R/'dry05/reuse.json')
    assert len(m)==176 and all(sha(v['source'])==v['sha'] for v in m.values())
    assert len({x['key'] for x in rows(R/'dry05/requests.jsonl')})==104

def test_separate_content_and_ic():
    """A 1-to-5 IC judgment must never supply any of the four Content scores."""
    from scripts.experiments.core26.eval import deck,new_cache,replay,KEYS
    base=R.parent/'ic_20261221_r1/prep04'
    if not (base/'official/config.json').exists():
        pytest.skip('no external official jobs')
    sc,refs=deck.source()
    _,db=new_cache(sc,refs)
    matched=[]
    for j in rows(base/'extra.jsonl'):
        k=(j['id'],j['key'])
        paths=[f for f,item in db[k] if item==j]
        assert base/'official/config.json' in paths
        assert all('ic0' not in f.parent.name for f in paths)
        if not matched:
            item=replay(sc,j,base/'official/calls')
            if item:
                assert set(item['scores'])==set(KEYS)
                assert sha(item['source'])==item['sha']
                matched.append(item)
    if list((base/'official/calls').glob('*.score')):
        assert matched

def test_idle_requires_empty_gpu_and_queue():
    from scripts.experiments.core26.idle import clear
    a=read(R/'access01/verified.json')
    assert clear(a)
    assert not clear(dict(a,queue='new job'))
    assert not clear(dict(a,info=a['info']+'39155 adaptive_other/fit\n'))
    assert not clear(dict(a,info=a['info'].replace(a['uuid'],'another-device')))
    assert not clear(dict(a,info=a['info'].rstrip()[:-1]+'1'))

def test_actual_card_payload():
    v=read(R/'boundary01/verified.json')
    assert v['plan']==sha(R/'plan.json')
    for k,n,removed in [('dev',362,[46,136]),('fit',309,[43])]:
        a=v['actual'][k]
        assert a['visible']==n and a['filtered']==removed and a['visible_same']==[]
        assert a['actual']==sha(DATA/(k+'.jsonl'))
        assert v['files'][k+'.jsonl']==sha(R/'boundary01'/(k+'.jsonl'))
    assert v['overlap']['strict_text']==47

def test_reuse_does_not_rewrite_frozen_supervision():
    from scripts.experiments.core26.corpus import cleaned
    src=R/'reusable01'
    val=read(src/'verified.json')
    assert val['training']==sha(DATA/'fit.jsonl') and val['file']==sha(src/'materials.jsonl')
    assert val['updates']==val['api']==0
    a=rows(src/'materials.jsonl')
    assert sum(x['first'] is not None for x in a)==29
    assert all(cleaned(x['training_text'])==x['demo'] for x in a)
    assert [x['i'] for x in a if x['changed']]==[19]
    assert '数回题题' in a[19]['training_text'] and '数回题题' not in a[19]['demo']
    assert not a[19]['first'] and not a[19]['teacher_feedback_only']
    for risky in ['[111]','第31题','【113】','题题','道道题']:
        with pytest.raises(AssertionError):cleaned(risky)

def test_no_averaging_missing_and_exact_decomposition():
    from scripts.experiments.core26.changes import present,METRICS
    cases=[dict(i=i+1,old='error',new='step',old_history='other',new_history='linked',length=-1,
                dimensions=dict.fromkeys(METRICS,1 if i<58 else -1)) for i in range(72)]
    t=present(cases)
    assert t['full'] and t['n_graded']==t['n']==72
    assert t['delta']==(58-14)/72
    assert t['math']['error>step']['contribution']==t['history']['other>linked']['contribution']==t['delta']
    assert t['math_improved_score_down']==list(range(59,73))
    cases[5]['dimensions']=None
    t=present(cases)
    assert t['n_graded']==71 and not t['full'] and 'delta' not in t
    assert 'delta' not in t['math']['error>step'] and t['math']['error>step']['n']==72

def test_readout_card_outside(tmp_path):
    from scripts.experiments.core26.readout import export
    item=dict(i=1,current='当前题\n[11]\n5+4\n知识点: 和',image=False,old=[],
              answers=['你做过[323]','看看[101]和[57]'],
              outside=dict(recovered=['[323]\n3+4\n时间: 2021\n结果: 正确'],tied=['57'],never=['101']))
    assert export(tmp_path,[item])==2
    for label in ['A','B']:
        bodies=rows(tmp_path/('reader_'+label)/'responses.jsonl')
        assert all('arm' not in x and 'scores' not in x and 'i' not in x for x in bodies)
        a,b=sorted(bodies,key=lambda v:len(v['answer']))
        assert a['outside']==dict(earlier=['[323]\n3+4\n结果: 正确'],ties=[],never=[])
        assert b['outside']==dict(earlier=[],ties=['57'],never=['101'])

def test_history_multiple_visits_visible():
    from scripts.experiments.core26.links import RULE
    d=R/'links02';v=read(d/'verified.json')
    assert v['rule']==sha(RULE) and all(sha(d/k)==s for k,s in v['inputs'].items())
    cases=rows(d/'cards.jsonl')
    assert sum(len(x['outcomes']) for c in cases for x in c['old'].values())==362
    assert len(cases)==140 and v['useful']==114
    assert {k:v for k,v in cases[117]['old']['1315'].items() if k!='text'}=={'outcomes':[False,True],'ok':None}
    vis=sorted(card(rows(DATA/'dev.jsonl')[117])['可引用历史'],key=date)
    assert vis[1].startswith('[1315]') and vis[2].startswith('[1315]')
    assert vis[1].endswith('错误') and vis[2].endswith('正确')
    from datetime import datetime
    assert (datetime.fromisoformat(date(vis[2]))-datetime.fromisoformat(date(vis[1]))).total_seconds()==41

def test_grade_replay_without_transport_or_duplicate(tmp_path,monkeypatch):
    import contextlib
    from types import SimpleNamespace as NS
    from scripts.experiments.core26 import grading as g
    sc,refs=g.deck.source()
    old=read(R/'dry05/reuse.json')
    sample=[j for j in rows(R/'dry05/b0.jsonl') if j['slot'] in old and old[j['slot']]['source'].endswith('.score')][:2]
    assert len(sample)==2
    saved={j['key']:read(Path(old[j['slot']]['source']).with_suffix('.json')) for j in sample}
    observed=[]
    def replay_only(**kw):
        key=g.deck.digest(kw['messages'])
        assert key in saved and key not in observed
        observed.append(key)
        raw=saved[key]
        return NS(model=raw['model'],model_dump=lambda mode:raw,
             choices=[NS(message=NS(content=raw['choices'][0]['message']['content']))])
    mock=NS(chat=NS(completions=NS(create=replay_only)))
    monkeypatch.setattr(g.engine,'service',lambda:(mock,NS(model=g.deck.MODEL,url=g.deck.GATEWAY)))
    monkeypatch.setattr(g.engine,'campus_connection',contextlib.nullcontext)
    monkeypatch.setattr(g.engine,'ThreadPoolExecutor',g.CheckedPool)
    monkeypatch.setattr(g,'CALLS',tmp_path/'calls')
    monkeypatch.setattr(g.engine,'time',NS(monotonic=lambda:0,sleep=lambda s:None,time=lambda:0))
    def cells(sc2,refs2):
        assert sc is sc2 and refs==refs2
        yield 'all',sample
        yield 'already_scored',sample
    g.engine.execute(tmp_path,2,0,cells)
    assert len(observed)==len(saved) and g.engine.budget(g.CALLS)==(2,0)
    for j in sample:
        assert g.replay(sc,j,g.CALLS)['scores']==old[j['slot']]['scores']

def test_originals_all_public_development_rows():
    from scripts.experiments.core26.figures import verified,answers,current,SRC
    keys=verified('figures01');assert len(keys)==92
    assert len(keys['449']['figures'])==3 and len(set(keys['449']['source_pointers']))==1
    assert len(keys['449']['people'])==13 and keys['449']['kind']=='X'
    assert keys['188']['kind']=='V' and keys['5735']['kind']=='T'
    xes=read(SRC)
    for i,a in enumerate(rows(DATA/'dev.jsonl'),1):
        q=qid(a);orig,refs=current(xes,a)
        assert i in keys[q]['people'] and answers(keys[q]['answer'],orig)
        assert not answers('0',orig) and refs==keys[q]['source_pointers']
    assert sum(bool(x['figures']) for x in keys.values())==29
    assert sum(len(x['people']) for x in keys.values() if x['kind'] in 'NT')==94

def test_figure_attestation(tmp_path):
    from scripts.experiments.core26.figures import parse
    m=[dict(i=1,image=True,answers=['图中底是20','先找垂线','如图两角一定都是100度'])]
    p=tmp_path/'picture01.tsv'
    p.write_text('1\tPG P MrG\ta「底是20」c「两角一定都是100度」\n',encoding='utf8')
    a,b,c=parse(tmp_path,m,True)[1]
    assert a['unseen'] and a['math']=='P' and b['quote'] is None and c['type']=='关系'
    for text in ['1\tPG P MrG\tc「两角」','1\tP P M\tc「两角」','1\tP P MrG\tc「均100度」']:
        p.write_text(text,encoding='utf8')
        with pytest.raises(AssertionError):parse(tmp_path,m,True)

def test_more_archived_formats():
    data=read(R/'inventory01/verified.json')
    assert data['n']==280 and data['needed']==104 and data['potential_matches']==0
    assert sum(data['by_source'].values())==176 and data['api']==0
    assert data['file_check']==sha(R/'inventory01/scan.json')

def test_recheck_shapes_paths_and_totals():
    from scripts.experiments.core26.figmath import arithmetic
    results=arithmetic()
    assert results['2815']==[27] and results['2559']==[8]
    assert results['779']==[10] and results['782']==[35] and results['4138']==[60]
    assert results['5002']==[712,6] and results['3646']==[35,8]
    assert len(results)==26 and '449' not in results
    v=read(R/'figure_math01/verified.json')
    assert v['numeric_people']==39 and v['source']==sha(R/'figures01/verified.json')

def test_approval_checks_inventory(tmp_path,monkeypatch):
    from scripts.experiments.core26 import grading as g, dump
    monkeypatch.setattr(g,'R',tmp_path);monkeypatch.setattr(g,'C',tmp_path/'content')
    (tmp_path/'plan.json').write_text('test')
    d=tmp_path/'dry';d.mkdir()
    out=tmp_path/'inv';out.mkdir()
    low=945
    dump(d/'verified.json',dict(needed=low))
    dump(out/'scan.json',{'overlaps':[]})
    info=dict(dry=sha(d/'verified.json'),api=0,needed=low,n=1120,potential_matches=0,file_check=sha(out/'scan.json'))
    dump(out/'verified.json',info)
    dump(tmp_path/'content_budget.json',dict(dry=info['dry'],plan=sha(tmp_path/'plan.json'),
        needed=low,limit=low+48,prior_task_calls=0,ceiling=1000,retries=48,inventory='inv',inventory_proof=sha(out/'verified.json')))
    assert g.authorize(d)['limit']==993
    (out/'scan.json').write_text('{"overlaps":["new"]}')
    with pytest.raises(AssertionError):g.authorize(d)

def test_results_labels_and_comparison_order():
    from scripts.experiments.core26.tables import names,paired_names,cell
    assert list(names)==list(SPECS)
    assert list(paired_names)[:9]==verify()['paired']
    assert cell(dict(delta=.1,low=-.001,high=.2))=='+10.0 [−0.1, +20.0]'
    assert cell(None)=='缺评'

def test_number_offsets_follow_actual_tokens():
    from scripts.experiments.core26.numbers import taken
    tok=engine()
    s='参考[345]和【6】'
    pieces=[tok.encode(x,add_special_tokens=False).ids for x in ['参考[','34','5',']和【','6','】']]
    tokens=sum(pieces,[])
    signals=taken(tokens,[.1*j for j in range(len(tokens))],s,tok)
    assert [x['digits'] for x in signals]==['345','6']
    assert sum(len(x['position']) for x in signals)==len(pieces[1]+pieces[2]+pieces[4])
    assert signals[0]['position'][0]==len(pieces[0])
    with pytest.raises(AssertionError):taken(tokens,[1.]*len(tokens),'参考[356]和【6】',tok)

def test_number_gradient_scope():
    v=read(R/'numbers01/verified.json')
    assert v['deployment']==sha(R/'numbers01/deployment.jsonl')
    a=v['summary']['b6']
    assert a['deploy_old']==31 and a['deploy_outside']==0
    assert a['ce_prefix']==5 and a['rollout_outside']==10 and a['rollout_old']==52
    assert a['digit_positions']==a['digit_positions_nonzero']==221

def test_old_feedback_compared_to_exact_student_draft():
    folder=R/'exposure01'
    from scripts.experiments.core26.trajectory import load,ARMS
    d,items=load('exposure01');v=read(d/'verified.json')
    assert v['binding']==sha(folder/'binding.json') and v['records']==sha(d/'verdicts.jsonl')
    assert all(sha(d/k)==s for k,s in v['marks'].items())
    by={x['i']:x for x in items}
    for arm in ARMS:
        roll=rows(R/(arm+'_full01')/'result/rollouts.jsonl')
        selected=[x for x in rows(d/'verdicts.jsonl') if x['arm']==arm]
        assert len(roll)==128 and len(selected)==29 and {x['i'] for x in selected}==set(by)
        assert all(roll[x['i']]['response']==by[x['i']]['answers'][x['j']] for x in selected)
        assert sum(v['stats'][arm]['all'].values())+v['stats'][arm]['uncovered']==len(roll)

def test_openings_use_the_first_clause_not_a_later_question():
    from scripts.experiments.core26.supplement import intro,evidence,identifiers
    assert intro(' 你做对过这道题吗？')==(True,True)
    assert intro('你做对过一道类似的题，还记得那次吗？')==(True,False)
    assert intro('小同学，你做对过这道题吗？')==(False,False)
    assert list(map(evidence,[[],[False],[False,True],[True]]))==['none','incorrect','mixed','correct']
    assert identifiers('第414题和题号为4137的题，再看题目5179，填第27天。[117]')==['4137','414','5179']
    assert identifiers('137里面有几个22，每人能拿2个吗？')==[]


def test_paired_question_omission_preserves_multiplicity():
    from scripts.experiments.core26.supplement import sensitivity
    d=sensitivity(['a','a','a','b'],[1,1,1,0],[0,0,0,1])
    assert d['delta']==.5 and d['macro_item']==0 and d['drop_min']==-1 and d['drop_max']==1
    assert d['by_item']['a']==dict(n=3,difference=3,omit=-1.0)
    with pytest.raises(AssertionError):sensitivity(['a'],[1],[1])


def test_final_ratings_are_the_locked_blind_material():
    from scripts.experiments.core26 import figures,rating
    d,ms=rating.material('blind01')
    stamp=read(R/'consistency01/verified.json')
    assert stamp['mismatches']==0 and len(ms)==stamp['learners']==140
    assert stamp['files']=={p.name:sha(p) for p in d.glob('*.tsv')}
    assert sum(len(m['answers']) for m in ms)==stamp['unique_within_person']==1105
    keys=read(d/'key.json')
    labels=rating.parse(d,ms,True);pictures=figures.parse(d,ms,True)
    results=rows(R/'ratings01/verdicts.jsonl')
    fb={(x['arm'],x['i']):x for x in rows(R/'figure_rates01/decisions.jsonl')}
    assert len(fb)==len(results)==1120
    original={a:rows(R/(a+'_full01')/'result/responses.jsonl') for a in SPECS}
    for x in results:
        i=x['i'];a=x['arm'];ind=keys[str(i)][a];s=ms[i-1];y=fb[a,i]
        assert x['response']==s['answers'][ind]==original[a][i-1]['content']
        assert x['id']==original[a][i-1]['id'] and x['q']==s['q']==y['q']
        assert (x['code'],x['kind'])==rating.mark(labels[i][0][ind])
        assert y['D']==int('D' in x['code'])
        if s['image']:
            assert x['code'][0]=='I' and y['math']==pictures[i][ind]['math']
        else:
            assert y['math']==x['code'][0] and y['unseen']==0
        assert y['M']+y['P']+y['W']+y['U']==1
        assert y['step']==int(y['P'] and not y['D'])
        if y['M'] or y['unseen']:assert y['quote']


def test_opening_source_and_optional_exclusions():
    p=R/'supplement03'
    a=read(p/'verified.json')
    assert a['api']==0 and all(sha(p/f)==v for f,v in a['files'].items())
    s=read(p/'summary.json');v=read(R/'ratings01/summary.json')['all']['tally']
    assert s['training']==dict(n=128,local=29,any_correct=127,demo=22,fallback=18)
    for arm,g in s['groups'].items():
        x=g['all']
        assert x['n']==140 and g['text']['n']==86 and g['strict']['n']==72
        assert g['omit128']['n']==139 and g['no_449']['n']==127
        assert x['wrong']==x['silent_wrong']+x['explicit_wrong']==v[arm]['wrong_facts']
        assert g['text']['M']==v[arm]['M'] and g['text']['credible_step']==v[arm]['strict_step']
        assert 0<=x['linked_step']<=x['credible_step']<=x['visible']<=x['usable']
    assert s['groups']['b3']['all']['opening']==139
    assert s['groups']['b3']['none']['question']==4
    assert s['groups']['raw']['all']['extra']==5
    assert s['groups']['b3']['incorrect']['same_and_reversed']==2


def test_prior_reference_disambiguation():
    from scripts.experiments.core26.referents import check_event
    folder=R/'referents01'
    info=read(folder/'verified.json')
    assert all(sha(folder/f)==h for f,h in info['files'].items())
    ev=rows(folder/'events.jsonl')
    assert len(ev)==128 and [x['row'] for x in ev if x['type']=='A']==[3,9,14,24,34,100]
    assert [x['row'] for x in ev if x['type']=='A' and x['referent_mixed']]==[3,9,14,24]
    a=ev[8];assert a['removed_id']==['2425'] and a['identified'][0]['result']=='正确'
    assert len(a['events'])==2 and {x['result'] for x in a['events']}=={'正确','错误'}
    assert '商是9、余数是7' in a['after']
    assert ev[72]['source']=='cached_link' and len(ev[72]['full'])==6
    span=info['summary']['current']
    assert span['zero_based_token_range']==[36,43] and span['including_stop']==65
    assert len(span['groups'])==6 and all(z['min_norm']>0 and z['positions']==7 for z in span['groups'].values())
    with pytest.raises(AssertionError):
        check_event(dict(type='U',row='1',matches='1',used='1'),[dict(q='1',result='正确'),dict(q='1',result='错误')])


def test_corrected_freeze_and_cached_readout():
    import subprocess,sys,os
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
    src="""from scripts.experiments.core26.corrected import enter
enter()
from scripts.experiments.core26 import R,sha,read,rows,EOS,engine,prompt,encode
from scripts.experiments.core26.plan import verify,AUD,DATA
from scripts.experiments.core26.execute import attest,cohort
from scripts.experiments.core26.repair import FIRST
from scripts.experiments.core26.learn import target
a=verify()
assert R.name.endswith('_r2') and a['smoke']==[72,38,77,79]
assert read(FIRST/'plan.json')['definition']['fit']==a['fit']
assert sha(FIRST/'data02/dev.jsonl')==sha(DATA/'dev.jsonl')
fit=rows(DATA/'fit.jsonl');old=rows(FIRST/'data02/fit.jsonl')
c=rows(AUD/'materials.jsonl');u=rows(DATA/'p0.jsonl')
assert len(fit)==len(old)==128 and len(c)==len(u)==128
assert all([x[k]==y[k] for x,y in zip(fit,old)].count(True)==128 for k in ['public','teacher','id','q','kind','extra'])
assert [x['i']+1 for x,y in zip(fit,old) if x['full']!=y['full']]==[3,9,14,20,22,24,34,46,48,73,89,100]
assert [x['i']+1 for x,y in zip(fit,old) if x['corr']!=y['corr']]==[39,78,80]
for k,r,x in zip(fit,c,u):
 assert k['full']==encode(r['demo'])+[EOS]
 assert x['variants']['E']==k['extra'] and k['public']==x['public']
 assert '另一组对边' not in r['demo']+k['teacher'][-1]['content']
 for kind in ['full','first']:
  gold,mask=target(k,kind)
  assert gold and len(gold)==len(mask) and sum(mask)>0
  if kind=='first' and r['first']:
   n=len(r['first']['prefix'])
   assert gold[:n]==x['pre']==r['first']['prefix'] and not any(mask[:n])
   assert gold[n:]==x['good']==encode(r['first']['first']) and all(mask[n:]) and gold[-1]!=EOS
   assert x['bad']==encode(r['first']['negative'])
  else:assert gold==k['full'] and all(mask)
assert sum(len(x['pre']) for x in u)==589
assert '这条底与它的对边' in c[72]['demo'] and c[77]['first']['pre']=='小同学，'
assert '12盒牛奶' in c[77]['first']['first'] and '9颗糖' in c[77]['first']['first']
assert '冰糕' in c[38]['first']['first'] and '等边三角形' in c[79]['first']['first']
for arm in ['b0','raw']:
 for m,n in [('full',140),('short',4)]:
  v=attest(R/(arm+'_'+m+'01'))
  assert v['reused'] and v['n']==n and not v['steps'] and v['plan']==sha(R/'plan.json')
  assert v['original_plan']==sha(FIRST/'plan.json') and v['new_gpu_seconds']==0
"""
    p=subprocess.run([sys.executable,'-B','-X','utf8','-c',src],capture_output=True,creationflags=flags,
                     env={**os.environ,'PYTHONIOENCODING':'utf8'},timeout=120)
    assert p.returncode==0,p.stderr.decode('utf8','replace')

def test_shared_grading_cap_and_interarm_repeats():
    from scripts.experiments.core26.budget import choose
    from scripts.experiments.core26.prior import PROOF
    assert PROOF==sha(R/'account01/verified.json')
    available=1000-read(R/'account01/verified.json')['calls']
    assert available==674
    by={k:[dict(arm=k,slot=k+str(i),key=k+'_'+str(i)) for i in range(140)] for k in SPECS}
    by['b6'][0]['key']=by['b1'][0]['key']
    # One B6 job already has a B1 owner. Already matched baseline requests are absent.
    jobs=[j for k in SPECS for i,j in enumerate(by[k]) if not (
          (k=='b6' and i==0) or (k=='raw' and i<80) or (k=='b0' and i<133))]
    todo,plan=choose(jobs,by,available)
    assert plan['primary_only'] and len(todo)==627 and plan['limit']<=674
    assert by['b1'][0] in todo and by['b1'][1] not in todo and not any(j['arm']=='b5' for j in todo)
    assert plan['retries']==32 and plan['secondary_deferred']==279
    with pytest.raises(AssertionError):choose(jobs,by,626)
    with pytest.raises(AssertionError):choose(jobs+[jobs[0]],by,available)
    few,small=choose(jobs[:60],by,available)
    assert few==jobs[:60] and not small['primary_only'] and small['limit']==64
    assert choose([],by,available)[1]['limit']==0

def test_prevent_new_paid_calls_on_closed_first_round(monkeypatch):
    from scripts.experiments.core26 import grading
    monkeypatch.setattr(grading,'hidden',lambda:None)
    with pytest.raises(RuntimeError,match='closed'):
        grading.online('never','unavailable')

def test_read_only_matched_sources_v2():
    from scripts.experiments.core26.prior import SECOND
    from scripts.experiments.core26 import labels
    d=SECOND/'dry01'
    v=read(d/'verified.json')
    assert v['api']==0 and v['archived']=={'raw':80,'b0':133} and v['needed']==67
    assert all(sha(d/k)==q for k,q in v['manifest'].items())
    prior=set(z['key'] for z in rows(R/'account01/attempts.jsonl') if z['ok'])
    assert not {j['key'] for j in rows(d/'requests.jsonl')}&prior
    a=read(d/'reuse.json')
    assert sum('core26_20261221_r1/content/' in v['source'] for v in a.values())==37
    assert all(sha(u['source'])==u['sha'] for u in a.values())
    b,vs,images=labels.old()
    reuse,needs=labels.match(b,vs,images,b)
    assert len(reuse)==1105 and not needs
    for t in b:
        prev={z['pos']:z for z in reuse if z['i']==t['i']}
        one,two=labels.compose(t,prev,{},'核对')
        assert bool(two)==t['image'] and one.split('\t')[1].split()==vs[t['i']][0]

def test_no_blind_mapping_from_just_a_different_student():
    from scripts.experiments.core26.labels import match,compose
    items=[dict(i=i,current='同题',q='1',old=['旧题'],image=False,answers=[s]) for i,s in enumerate(('相同','不同'),1)]
    keep,todo=match(items,{1:(['P'],'注'),2:(['W'],'注')},{},[items[0],{**items[1],'answers':['相同']}])
    assert [t['i'] for t in keep]==[1] and [t['i'] for t in todo]==[2]
    v={**items[0],'image':True,'answers':['图中明明是垂线。']}
    p,g=compose(v,{},{0:'MrGO'},'a「明明是垂线」没有依据。')
    assert p.split('\t')[1]=='IO' and g.split('\t')[1]=='MrG'
    with pytest.raises(AssertionError):compose(v,{},{0:'MrGO'},'a「25」')
    with pytest.raises(AssertionError):compose(v,{},{0:'WD'},'错误')

def test_feedback_shift_and_target_coverage():
    from scripts.experiments.core26.prior import SECOND as ROOT
    from scripts.experiments.core26.reference import labels
    p=read(ROOT/'study01/verified.json');v=read(ROOT/'study01/summary.json')
    assert p['unchanged']==116 and p['paired_changes']==[39,78,80] and p['zero_step']
    assert (v['E']['margin']['plus'],v['E']['absolute'],v['F']['absolute'])==(28,0,23)
    assert v['E']['M']=={'n':6,'lowers':3} and v['E']['H']=={'n':22,'lowers':16}
    lab=[labels(x,y) for x,y in zip(rows(ROOT/'audit02/materials.jsonl'),rows(ROOT/'data02/fit.jsonl'),strict=True)]
    assert lab==rows(ROOT/'reference01/rows.jsonl')
    assert sum(x['full'] for x in lab)==104 and sum(x['first'] for x in lab)==85
    assert sum(x['first'] for x in lab if x['kind']=='H')==3
    assert sum(x['first_token_direct'] for x in lab)==99 and sum(x['old_context'] for x in lab)==8

def test_kappa_disagrees_on_ties_and_undefined_if_constant():
    from scripts.experiments.core26.crosscheck import agreement
    q=agreement(['P','P','M','M'],['P','P','M','P'])
    assert q['matrix']==[[1,1],[0,2]] and q['kappa']==.5 and q['observed']==.75
    assert agreement([0,0],[0,0])['kappa'] is None
    assert agreement([1,0,1],[1,0,1])['kappa']==1
    assert agreement([1,0],[0,1])['kappa']==-1
    with pytest.raises(AssertionError):agreement([0],[1,0])

def test_human_form_ids_quotes_and_full_coverage():
    from scripts.experiments.core26.crosscheck import validate_response,verify_export,id_for
    x={'math':'M','flags':'DOB','sub':'a','quote':'2+3=6','note':'2 加 3 为 5'}
    t=validate_response(x,'先看 2 + 3 = 6。',False)
    assert t['error']==t['D']==t['O']==t['B']==1 and not t['step']
    for change in (dict(flags='XX'),dict(flags='OO'),dict(math='I'),dict(note=''),dict(quote='2+3=7'),dict(sub='')):
        with pytest.raises(AssertionError):validate_response({**x,**change},'2+3=6',False)
    im=dict(math='I',flags='O',sub='',quote='',note='此前做错')
    assert validate_response(im,'',True)['O']==1
    with pytest.raises(AssertionError):validate_response(im,'',False)
    y={'one':{'answer':'2+3=6','image':False},'two':{'answer':'','image':True}}
    ka=id_for('A','one','digest');kb=id_for('B','one','digest');kc=id_for('A','two','digest')
    assert len({ka,kb,kc})==3
    source={'form':'A','stamp':'digest','marks':{ka:x,kc:im}}
    lookup={ka:'one',kc:'two'}
    assert len(verify_export(source,'A','digest',lookup,y))==2
    for edits in (dict(form='B'),dict(stamp='earlier'),dict(marks={ka:x})):
        with pytest.raises(AssertionError):verify_export({**source,**edits},'A','digest',lookup,y)

def test_first_divergence_uses_exact_same_sample_and_checks_both_branches():
    from scripts.experiments.core26.branches import compare,ARMS
    d={k:rows(R/(k+'_full01')/'result/rollouts.jsonl')[:12] for k in ARMS}
    t=compare(d)
    assert len(t)==12 and sum(b['changed'] for b in t)==2
    assert all(not b['norm_different'] for b in t[:10])
    for arm,i,name in [('b4',11,'tokens'),('b6',10,'ce_gradient'),('b2',0,'kl_gradient'),('b5',9,'teacher')]:
        old=d[arm][i][name]
        d[arm][i][name]=old.copy()
        d[arm][i][name][0]+=1
        with pytest.raises(AssertionError):compare(d)
        d[arm][i][name]=old
    assert compare(d)==t

def test_whole_same_question_prep_uses_card_and_successful_events_only():
    from scripts.experiments.core26.prep import inspect_pair,summary
    from copy import deepcopy
    x=rows(R.with_name('core26_20261221_r2')/'data02/fit.jsonl')
    s=summary([inspect_pair(t) for t in x])
    assert s['mode']==dict(relation=69,specific=3,none=56)
    assert s['questions']==57 and s['repeated']==s['same_tip']==s['same_question']==30
    assert s['same_link']==9 and s['explicit']==[13,69,78] and s['none']==[67]
    for i,old,new in [(77,'仅有[423]','仅有[423]、[0]'),(77,'卡中[423]','卡中[0]'),(77,'教师备课','题干'),(0,'当前题','题')]:
        bad=deepcopy(x[i])
        assert old in bad['teacher'][1]['content']
        bad['teacher'][1]['content']=bad['teacher'][1]['content'].replace(old,new,1)
        with pytest.raises(AssertionError):inspect_pair(bad)

def test_content_only_official_resume_reused_no_partial_mean():
    d=R.with_name('core26_20261221_r2')/'recap_test01'
    receipt=read(d/'verified.json')
    assert receipt['mode']=='check' and receipt['api']==0
    assert receipt['upstream']=='ba40af3b9e976f5960c42a15a645c0e9c3a7d718'
    assert receipt['script']==sha(S/'recap.py')
    for k,n in {'raw':80,'b0':133}.items():
        x=receipt['groups'][k]
        assert x['n']==140 and x['scored']==n and x['avg_scores'] is None
        assert x['new']==x['api']==0
        assert x['predictions']==sha(d/k/'pred.jsonl') and x['records']==sha(d/k/'cached_content.jsonl')
        assert sum(t['content_scores'] is not None for t in rows(d/k/'cached_content.jsonl'))==n

def test_arithmetic_review_never_substitutes_variables_or_evidence():
    from scripts.experiments.core26.spot import number,math_runs
    from fractions import Fraction
    assert number('7*(3-2)+2/5')==Fraction(37,5)
    assert number('0.3-0.1')==Fraction(1,5)
    cases=list(math_runs('先看（2+3=5），再看 7 × (2+1) = 20。'))
    assert [z['equal'] for z in cases]==[True,False]
    assert list(math_runs('算出那个数是15×7+6=105。这次也一样。'))[0]['values']==['111','105']
    for text in ['23÷5=4余3','X+2=8','3×1/0=5','7×2=14%','柏树+柏树+10=50','被除数+除数+6+3=68','8-3=□']:
        assert not list(math_runs(text))
    for raw in ['2*3x','1**9','1/2(2)','9'*120]:
        with pytest.raises(ValueError):number(raw)

def test_separate_choice_quality_from_recorded_correctness():
    from scripts.experiments.core26.quality import weak,teacher_line
    assert weak('单选: 量高\nA: 图2; B: 图 2; C: 图4')=='不同选项对应同一内容'
    assert weak('单选: 求解\nA: 选我即可查看答案')=='仅有查看答案选项'
    assert not weak('单选: 量高\nA: 图2; B: 图3')
    assert not weak('填空: ____')
    s='可用于回顾成功经验的题号仅有[2]、[23]。提示。'
    assert '仅有[23]。提示。' in teacher_line(s,{'23'})
    assert '不评价以前的表现' in teacher_line(s,set()) and '[' not in teacher_line(s,set())
    with pytest.raises(AssertionError):teacher_line(s,{'3'})

def test_candidate_never_replaces_live_fit_or_changes_public_side():
    d=R.with_name('core26_20261221_r2')
    a=read(d/'quality01/verified.json')
    assert a['used'] is False and a['updates']==a['api']==0
    assert a['ce_affected']==3 and a['teacher_affected']==4 and a['affected_opening_positions_per_trained_arm']==39
    original=rows(d/'data02/fit.jsonl');corrected=rows(d/'quality01/candidate_only.jsonl')
    assert len(corrected)==len(original)==128
    changes=[(x,y) for x,y in zip(corrected,original,strict=True) if x!=y]
    assert {x['i']+1 for x,y in changes}=={37,43,46,74}
    for x,y in changes:
        assert {k for k in x if x[k]!=y[k]}<= {'teacher','full'}
        assert x['id']==y['id'] and x['public']==y['public'] and x['teacher']!=y['teacher']
        assert x['corr'] is None and not x['extra'] and (x['full']==y['full'])==(x['i']==45)

def test_praise_sensitivity_only_removes_flagged_ambiguity():
    from scripts.experiments.core26.sensitivity import praise
    assert praise('刚才那道题你做得非常棒！')
    assert not praise('刚才那道题你做得非常棒！你做对过这道题。')
    d=R.with_name('core26_20261221_r2')
    y=rows(d/'sensitivity01/paired.jsonl')
    assert len(y)==1120 and {x['i'] for x in y if x['weak']}=={91,109,113}
    assert all(0<=x['relaxed']<=x['wrong'] and x['praise_warning']<=x['O'] for x in y)
    assert all(x['step']<=x['maximum_step']<=1 and x['minimum_M']<=x['M'] for x in y)

def test_first_and_last_token_of_short_repeated_error():
    from scripts.experiments.core26.patterns import find_end
    class Toy:
        def decode(self,ids,skip_special_tokens):
            return ''.join('错 误好错 误'[k] for k in ids)
    v=find_end(list(range(7)),'错 误好错 误','错误',Toy())
    assert v==dict(first=3,last=7,occurrences=2)
    with pytest.raises(AssertionError):find_end([0],'错','没有',Toy())
    with pytest.raises(AssertionError):find_end([0],'错误','错误',Toy())

def test_error_order_cannot_promote_a_step_after_the_error():
    from scripts.experiments.core26.sequence import aligned,split
    x=dict(id='1a',response='先加回50吨，再除以2，写等式',quote='先加回50吨，再除以2')
    a=dict(id='1a',code='L',fragment='先加回50吨',reason='可先倒推')
    # A correct instruction preceding an erroneous operation in the original extract
    # needs the earlier context, never a guessed token boundary.
    with pytest.raises(AssertionError):aligned(x,dict(a,fragment='写等式'))
    with pytest.raises(AssertionError):aligned(x,dict(a,id='1b'))
    assert aligned(dict(x,quote='再除以2'),a)['code']=='L'
    local=dict(P=0,M=1,U=0,W=0,D=1,step=0)
    assert split(dict(local=local,stage='U'))['upper']==1
    with pytest.raises(AssertionError):split(dict(local=local,stage='other'))

def test_error_order_conserves_original_denominators_and_membership():
    d=R.with_name('core26_20261221_r2')
    key=read(d/'order01/lock.json')
    assert key['rule']==sha(d/'第一步复核约定.md')
    assert all(sha(d/'order01'/n)==h for n,h in key['files'].items())
    a=rows(d/'ratings01/verdicts.jsonl');b=rows(d/'sequence01/detail.jsonl')
    assert len(a)==len(b)==1120
    assert all(all(x[k]==y[k] for k in x) for x,y in zip(a,b))
    m=[z for z in b if z['stage'] in ('F','L','U')]
    assert len(m)==246 and len({z['order_key'] for z in m})==243 and len({z['i'] for z in m})==77
    assert all(x['local']['M']==1 and not x['image'] for x in m)
    totals=read(d/'sequence01/summary.json')
    for scope,n in [('all',86),('strict',47)]:
        for arm,x in totals[scope]['count'].items():
            assert x['M']==x['F']+x['L']+x['uncertain'] and n==x['P']+x['M']+x['no_decision']

def test_restarted_invocations_count_untallied_claims_as_sent():
    d=R.with_name('core26_20261221_r2')
    restart=read(d/'grade01/app_restart.json')
    prior=read(d/'grade01/interrupted.json')
    assert prior==read(d/'grade02/before.json')['previous']
    assert prior['claims']==restart['valid']+restart['retry_or_unknown']==229
    assert len(restart['missing_response'])==prior['errors']['unknown']==3
    assert prior['claims']==sum(prior['reasons'].values())+sum(prior['errors'].values())
    assert all(sha(d/'content/calls'/k)==digest for k,digest in restart['all'].items())
    assert all(not (d/'content/calls'/k).with_suffix('.json').exists() for k in restart['missing_response'])

def test_content_comparison_weights_people_once_and_controls_exposure():
    from scripts.experiments.core26.accord import compare,combinations,SCORES
    def a(i,j,step,grade,words=100):
        return dict(i=i,q='q'+str(i),arm=str(j),key=str(j),slot=f'{i}_{j}',
                    text=True,D=0,M=1-step,step=step,assertion=0,wrong=0,specific=1,grounded=1,words=words,
                    stage='other' if step else 'F',scores=dict.fromkeys(SCORES,grade))
    p,q,r=a(1,1,1,5),a(1,2,0,3),a(1,3,0,1,79)
    dup=dict(p,arm='4',slot='1_4')
    g={1:[p,q,r,dup],2:[a(2,1,1,2),a(2,2,0,5)],3:[a(3,1,1,4)]}
    table,people,res=compare(g,'main')
    assert len(table)==3 and len(people)==2 and res['denominator']==3 and res['mean4']['delta']==0
    assert len(combinations(g[1],'repeat'))==4 and len(combinations(g[1],'near'))==1
    assert len(combinations([p,dict(r,words=80)],'near'))==1
    for flags in (dict(D=1),dict(assertion=1),dict(specific=0)):
        assert not combinations([p,dict(q,**flags)],'history_ok')
    assert len(combinations([p,dict(r,grounded=0,wrong=1,assertion=1)],'history'))==1
    with pytest.raises(AssertionError):combinations([p,dict(dup,scores=q['scores'])],'main')
    with pytest.raises(AssertionError):combinations([p,g[2][1]],'main')

def test_content_comparison_uses_only_frozen_primary_arms():
    from scripts.experiments.core26.accord import join,ARMS,combinations
    d=R.with_name('core26_20261221_r2')
    meta=read(d/'accord_inputs01/verified.json')
    values=rows(d/'accord_inputs01/records.jsonl')
    assert tuple(read(d/'content_budget.json')['arms'])==ARMS
    assert len(values)==meta['n']==840 and not any('scores' in x for x in values)
    assert sha(d/'教学分与数学约定.md')==meta['rule'] and sha(d/'accord_inputs01/records.jsonl')==meta['file']
    groups=join(values)
    for k,v in meta['counts'].items():
        lengths=[len(combinations(x,k)) for x in groups.values()]
        assert v['pairs']==sum(lengths) and v['n']==sum(x>0 for x in lengths)

def test_match_archival_feedback_including_arms_with_identical_grades():
    from scripts.experiments.core26.viewer import explanation
    from statistics import mean
    from scripts.experiments.main24.baseline import METRICS
    d=R.with_name('core26_20261221_r2')/'dry02'
    reuse=read(d/'reuse.json')
    samples={s['slot']:s for k in SPECS for s in rows(d/(k+'.jsonl'))}
    both=unique=single=0
    for slot,record in reuse.items():
        if 'source' not in record:continue
        z=samples[slot]
        p=record['scores']
        grade=mean(p[x] for x in METRICS)
        v=explanation(dict(record=record,mean4=grade,id=z['id'],scores=p,key=z['key']))
        if record['source'].endswith('.jsonl'):
            eligible=[i for i in rows(record['source']) if i['id']==z['id'] and i['content_scores']==p]
            assert len(eligible) in (1,2)
            same=[i for i in eligible if i['arm']==record['arm']]
            assert len(same)==1 and v==same[0]['reason']
            if len(eligible)>1:both+=1
            else:unique+=1
        else:
            assert v==read(record['source'])['reason']
            single+=1
    assert (both,unique,single)==(4,63,168)
    assert explanation(dict(record=None,mean4=None,scores=None)) is None

def test_prior_reference_and_event_order_in_same_card():
    from scripts.experiments.core26.parent import comparison
    from scripts.experiments.core26.neighbors import relative
    a={'old':['99','89'],'outside':['99'],'earlier':['99'],'absent':[]}
    b={'old':['99','200'],'outside':['200']}
    assert comparison(a,b)==dict(old=['99'],outside=[],recovered=[],absent=[])
    b['outside'].append('99')
    assert comparison(a,b)['recovered']==['99']
    assert relative('100',['99','101','20'])=={'99':-1,'101':1,'20':-80}

def test_parent_digit_trace_and_development_ids_recoverable():
    rr=R.with_name('core26_20261221_r2')
    for tag in ('neighbors01','parent01','outcome01'):
        base=rr/tag
        assert all(sha(base/p)==v for p,v in read(base/'verified.json')['files'].items())
    prior=rows(rr/'parent01/details.jsonl')
    assert len(prior)==128 and sum(x['observed']for x in prior)==33
    assert sum(len(r['position']) for p in prior for r in p['references'])==559
    assert sum(len(r['norm']) for p in prior for r in p['references'] if r['norm'] is not None)==137
    assert all(not x['matched'][k]['outside'] for x in prior for k in ('b2','b4','b5','b6'))
    out=rows(rr/'neighbors01/records.jsonl')
    assert len(out)==1120
    for x in out:
        assert set(x['outside'])==set(x['earlier']+x['same_time']+x['absent'])
        assert set(x['old'])==set(x['in_card']+x['outside'])
        assert len(x['outside'])==len(x['earlier'])+len(x['same_time'])+len(x['absent'])
        assert not set(x['outside'])&set(x['in_card'])
    unmatched=[x for x in out if x['absent']]
    assert {x['arm'] for x in unmatched}=={'b0'} and len(unmatched)==14
    near=[x for x in unmatched if str(int(x['q'])-1) in x['absent']]
    assert len(near)==11 and len({z['q'] for z in near})==9

def test_exclude_conflicting_events_and_mismatched_problem_wording():
    from scripts.experiments.core26.outcome import eligible,compare
    def survey(i,outcomes,current='abc',old='one'):
        return dict(i=i,q='15',current=current+'知识点',old=['[20]\n'+old+'知识点\n结果: '+z for z in outcomes])
    survey_rows=[survey(1,['正确','错误']),survey(2,['正确','正确']),survey(3,['错误'],'xyz'),
                 survey(4,['错误'],old='two'),survey(5,['错误'])]
    m,b=eligible(survey_rows,{1,2,3,4})
    assert not m and [i for k,i in b]==[1]
    m,b=eligible(survey_rows,{1,2,3,4,5})
    assert list(m.values())==[{2:'C',5:'W'}]
    assert compare('C','W')['both_match']
    assert not compare('M','M')['both_match'] and compare('M','M')['both_named']
    assert compare('M','C')['any_wrong'] and compare('M','C')['no_verdict']
    assert compare('C','C')['both_correct_claim']
    assert not compare('U','C')['both_named']

def test_natural_pairs_do_not_count_pair_count_as_people():
    d=R.with_name('core26_20261221_r2')/'outcome01'
    z=read(d/'summary.json')
    people=[x for x in rows(d/'observations.jsonl') if x['scope']=='all' and x['arm']=='b6']
    assert len(people)==26 and len({x['i'] for x in people})==22
    assert z['all']['b6']==z['all_id_only']['b6']|{'code':z['all']['b6']['code']}
    pairs=[x for x in rows(d/'pairs.jsonl') if x['scope']=='all' and x['arm']=='b6' and not x['number_only']]
    assert len(pairs)==22 and len([p for p in pairs if p['any_wrong']])==6
    assert {p['no'] for p in pairs if p['any_wrong']}=={33}
    assert {(p['yes'],p['no']) for p in pairs if p['both_correct_claim']}=={(4,33),(106,33)}
    assert z['strict']['b6']['pairs']==2 and z['strict']['b6']['people']==3

def test_new_grading_slots_are_deduplicated_by_content_not_owner_arm():
    from scripts.experiments.core26.summary import PRIMARY
    r=R.with_name('core26_20261221_r2')
    archive=read(r/'dry02/reuse.json')
    table=[z for k in PRIMARY for z in rows(r/'dry02'/(k+'.jsonl'))]
    needed=[z['key'] for z in table if 'scores' not in archive.get(z['slot'],{})]
    paid=rows(r/'budget01/requested.jsonl')
    assert len(table)==840 and len(table)-len(needed)==228
    assert set(needed)=={x['key'] for x in paid} and len(set(needed))==len(paid)==604
    assert len(needed)-len(set(needed))==8
    other=[z for z in paid if z['slot'].split('_')[0] not in PRIMARY]
    assert len(other)==4
    assert all(any(y['key']==z['key'] and y['slot'].startswith('b2_') for y in table) for z in other)

def test_six_groups_use_the_stored_training_targets_and_accurate_side_notes():
    out=R.with_name('core26_20261221_r2')
    d=out/'trace03'
    digest=read(d/'verified.json')
    assert digest['view']==sha(S/'inspection.js') and digest['program']==sha(S/'inspection.py')
    assert all(sha(d/f)==h for f,h in digest['files'].items())
    assert read(out/'trace_qa03/verified.json')['proof']==sha(d/'verified.json')
    a=rows(d/'逐题.jsonl')
    assert len(a)==128 and sum(x['demo_short'] for x in a)==13
    assert [x['row'] for x in a if x['guard']]==[37,43,46,74]
    assert [x['row'] for x in a if x['runs']['b6']['marked']=='S']==[65,113,115]
    for k in ('b1','b2','b3','b4','b5','b6'):
        z=rows(out/(k+'_full01/result/rollouts.jsonl'))
        assert len(z)==128
        for x,u in zip(a,z,strict=True):
            data=x['runs'][k]
            assert data['text']==u['response'] and data['step']==u['i']//4+1
            assert data['active']==sum(u['keep']) and data['sample']==len(u['tokens'] or [])
            assert data['loss']==u['loss'] and data['extra']==u['extra']
            assert data['masked']==u['keep'].count(0)
            assert data['local']==(k in ('b3','b4','b6') and x['first_decision']!='X')

def test_ordinary_self_teacher_comparison_preserves_every_learner_pair():
    from scripts.experiments.core26.added_teacher import contrast,scope
    d=R.with_name('core26_20261221_r2')/'plus_inputs01'
    v=read(d/'verified.json')
    assert all(sha(d/f)==h for f,h in v['files'].items())
    p=rows(d/'training.jsonl');xs=rows(d/'paired.jsonl')
    assert len(p)==128 and sum(q['same_ce'] for q in p)==99
    assert len(xs)==140 and len(scope(xs,'strict'))==72
    summary=read(d/'summary.json')
    for label,n in [('all',86),('strict',47)]:
        y=scope(xs,label)
        for k in ('M','step','strict_step','wrong_facts','grounded','tokens'):
            a=contrast(y,k,'b4-b3')
            assert a==summary[label]['effects']['b4-b3'][k]
            assert a['n']==(n if k in ('M','step','strict_step') else len(y))
            u=contrast(y,k,'b4-b3','b2-b1')
            assert u['delta']==pytest.approx(a['delta']-contrast(y,k,'b2-b1')['delta'])
    a=summary['all']['effects']['b4-b3']
    assert a['strict_step']['plus']==a['strict_step']['minus']==21
    assert a['M']['plus']==20 and a['M']['minus']==13
