"""Offline checks of the actual frozen training code, masks, assignment and statistics."""
import ast,itertools,zipfile
from collections import Counter
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from scripts.experiments.grounded42 import (R, J, SRC, PRIOR, PRE, read, rows, sha, fixture, inputs, qid, card, EOS, START, TEACHER)
from scripts.experiments.grounded42.adapt import choose, E, CONDITIONS
from scripts.experiments.grounded42.compare import contrast,flags
from scripts.experiments.grounded42.targets import guides, reviews
from scripts.experiments.grounded42.probe import question,span
from scripts.experiments.grounded42.trim import choose as trim
from scripts.experiments.grounded42.state import facts
from scripts.experiments.grounded42.links import pick
from scripts.experiments.dk_teacher128.compare import pair
from scripts.experiments.tutor_harness20.design import ids,encode,tokenizer
from scripts.experiments.education21.records import TABLE

def test_frozen_plan_and_panel():
    a,b,dev=inputs()
    v=read(R/'plan.json')
    assert START!=TEACHER and v['start']==START and v['teacher']==TEACHER
    assert v['fit']==[x['id'] for x in b] and v['dev']==[x['id'] for x in dev]
    assert len(a)==128 and len(dev)==140
    assert all(set(x)=={'id','prediction','public'} and '备课' not in str(x) for x in dev)
    assert v['pre']==sha(R/'预案.md') and v['components']['learn.py']==sha(PRIOR/'learn.py')
    d=read(R/'targets/exposure.json')
    assert d['changed_from_pool']==[43] and d['dev_repeat']==[46,136] and d['template']==sha(TABLE)
    for e,n in [('fit',42),('pool',64)]:
        t=d['groups'][e]
        assert t['same_template']==[93,124] and not t['same_q'] and not t['same_student'] and not t['no_time']
        assert len(t['dev_in_card'])==n

def test_content_and_teacher_isolation():
    b,c,e,f,m,s,t=map(fixture,('rawce','clean','cleance','rawce','math','state','trim'))
    assert e==c and f==b and len(reviews())==128
    for x,y,z,w,h in zip(b,c,m,s,t,strict=True):
        assert all(a['public']==x['public'] and a['id']==x['id'] and a['prediction']==x['prediction'] for a in (y,z,w,h))
        assert y['content']==z['content']==w['content']!=x['content']
        assert x['teacher']==y['teacher']==h['teacher']!=z['teacher']!=w['teacher']
        assert w['teacher'][1]['content'].startswith(z['teacher'][1]['content'])
        assert x['content'].startswith(h['content'])
    assert [sum(len(ids(x['content']))+1 for x in g) for g in (b,c,t)]==[22570,9191,9191]
    assert Counter(x['action'] for x in rows(R/'targets/review.jsonl'))=={'pass':31,'edit':82,'guide':8,'link':7}

def test_links_do_not_look_at_demo_or_same_cluster():
    x=fixture('clean')[1]
    ls=card(x)['可引用历史']
    t={qid(x):'a','2418':'b'}
    reg={(qid(x),'2418'):('换所求','顺算与逆算')}
    ev=dict(visible=ls,prior=ls)
    a=pick(x,ev,t,reg)
    assert a and a[0]['old']=='2418' and a==pick(dict(x,content='改写任意正文'),ev,t,reg)
    assert not pick(x,ev,{**t,'2418':'a'},reg)
    with pytest.raises(AssertionError):pick(x,dict(visible=ls,prior=[]),t,reg)
    assert facts([dict(y=0),dict(y=1)])==[1,2]

def test_advice_no_self_or_same_template():
    ls=rows(R/'targets/matches.jsonl')
    src=rows(E/'sources.jsonl');seen={x['i']:x for x in src}
    g=guides()
    tasks=rows(E/'conditions.jsonl')
    assert len(ls)==len(tasks)==128
    for z,v in zip(ls,tasks,strict=True):
        selected=choose(z,src,g)
        assert selected=={k:v[k] for k in selected}
        assert len({seen[i]['cluster'] for i in v['sources']})>=2
        assert all(seen[i]['id']!=z['id'] and seen[i]['q']!=z['q'] and seen[i]['cluster']!=z['cluster'] and seen[i]['topic']!=g[z['q']][0] for i in v['sources'])
        assert v['q']==tasks[v['swap']-1]['q']
        assert list(v['prompts'])==list(CONDITIONS)
        assert len(encode(v['prompts']['general']))==len(encode(v['prompts']['evolve']))
    assert choose(ls[0],[],g)['reason']=='一般'
    assert sum(bool(x['different']) for x in tasks)==101

def test_grading_from_exact_scored_responses():
    v=read(R/'pair01/stats.json')
    assert v['stats']['rawce']['ok']==140
    assert v['pairs']['b-rawce']['mean4']['mean']==pytest.approx(17/560)
    assert v['stats']['b']['local']['step']==42 and v['stats']['rawce']['local']['step']==49
    assert flags('PHL')['supported']==0 and flags('PBL')['supported']==1 and flags('PBL')['grounded']==0
    assert flags('PD')['step']==0 and flags('U')['step']==0 and flags('PL')['safe_step']==1

def compile_fn(source,fn):
    nodes=[u for u in ast.parse(source).body if isinstance(u,ast.FunctionDef) and u.name==fn]
    assert len(nodes)==1
    scope={'torch':torch}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'pinned_'+fn,'exec'),scope)
    return scope[fn]

def archived(path,fn):
    z=PRE/'code.zip'
    assert sha(z)==read(R/'plan.json')['components']['code.zip']
    with zipfile.ZipFile(z) as src:
        return compile_fn(src.read('scripts/experiments/study_cards/'+path+'.py').decode('utf8'),fn)

@pytest.mark.parametrize('n',[1,7,8,9,36,192])
def test_exact_mixed_update(n):
    torch.manual_seed(42)
    gt=torch.randint(11,(n+2,)); oh=torch.nn.functional.one_hot(gt,11)
    x=torch.randn(n+2,11,requires_grad=True)
    y=torch.randn(n,11,requires_grad=True)
    t=torch.randn(n,11,requires_grad=True)
    learn=compile_fn((PRIOR/'learn.py').read_text('utf8'),'losses')
    kld=archived('bridge_opd','loss_fn')
    mask=torch.ones_like(gt)
    ce,w=learn(x,gt,mask,'uniform')
    assert w==.5
    ((ce+w*kld(y,t,'forward'))/4).backward()
    wt=torch.ones(n);wt[:8]=3
    assert torch.allclose(x.grad,(x.softmax(-1)-oh)/(8*len(gt)),atol=1e-7)
    assert torch.allclose(y.grad,(y.softmax(-1)-t.softmax(-1))*wt[:,None]/(8*wt.sum()),atol=1e-7)
    assert t.grad is None
    f=SRC.parent/'paper21/train_ce.py'
    assert sha(f)==read(R/'plan.json')['components']['train_ce.py']
    z=x.detach().clone().requires_grad_(True)
    (compile_fn(f.read_text('utf8'),'masked')(z,gt,mask)/4).backward()
    assert torch.allclose(2*x.grad,z.grad,atol=1e-7)

def test_causal_shift():
    score=archived('content_opsd','logits')
    class Echo(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy=torch.nn.Parameter(torch.ones(1))
        def forward(self,input_ids,logits_to_keep,use_cache):
            assert not use_cache
            return SimpleNamespace(logits=input_ids[:,-logits_to_keep:,None].float())
    v=score(Echo(),[3,9,13],[41,19,EOS])
    assert v.flatten().tolist()==[13.,41.,19.]

@pytest.mark.parametrize('fa,fb',[(0.,1.),(1.,-1.)])
def test_question_cluster_weight(fa,fb):
    q=['7','7','33','1','3','3']
    a=np.arange(6,dtype=float)*fa
    b=np.arange(6,dtype=float)*fb
    assert contrast(a,b,q)==pair(a,b,q)
    a[1]=np.nan
    assert contrast(a,b,q)==pair(a,b,q)
    assert contrast(a,b,q)['compared']==5 and contrast(a,b,q)['ci'] is None

def test_offsets_and_last_question():
    s='小同学，😀你会算吗？请写一步。'
    seq=ids(s)
    v=question(seq,s)
    assert v['fragment']=='小同学，😀你会算吗？'
    p=span(seq,s,4,5)
    assert '😀' in p['coverage']
    for x in rows(R/'targets/review.jsonl'):
        z=question(ids(x['content']),x['content'])
        assert z['n']>=1 and z['fragment'] in z['coverage']
    split=ids('数学')+ids('题')
    assert tokenizer().decode(split)=='数学题'
    assert '学题' in span(split,'数学题',1,3)['coverage']

def test_closest_prefix():
    opts=[{1:0,5:0},{2:0,4:0},{8:0,15:0}]
    want=[3,7,10]
    loss=lambda q:(abs(sum(q)-sum(want)),sum((x-y)**2 for x,y in zip(q,want)))
    chosen=trim(opts,want)
    assert loss(chosen)==min(map(loss,itertools.product(*opts)))

def test_positions_are_only_on_online_sequence():
    p=R/'positions01'
    meta=read(p/'summary.json')
    assert sha(p/'where.jsonl')==meta['marks'] and sha(E/'locked.json')==meta['binding']
    audit=rows(p/'where.jsonl')
    bound=rows(E/'boundaries.jsonl')
    seq=rows(R/'clean_fit01/result/rollouts.jsonl')
    assert len(audit)==128 and sum(x['old_agrees'] for x in audit)==81
    assert sum(x['bad'] is not None for x in audit)==56
    assert sum(x['bad']['head'] for x in audit if x['bad'])==7
    for a,b,v in zip(audit,bound,seq,strict=True):
        assert a['i']==b['i'] and b['id']==v['id']
        if b['risk']=='过程':assert a['bad']['begin']>8
        for side,k,key in [('bad','bad','kl_gradient'),('question','good','ce_gradient')]:
            if b[k] is None:continue
            lo,hi=b[k]['start'],b[k]['end']
            assert max(v[key][lo:hi])>0 and (a[side]['begin'],a[side]['length'])==(lo+1,hi-lo)
            assert a[side]['norm_sum']==pytest.approx(sum(v[key][lo:hi]))
            assert (v['tokens'] if side=='bad' else v['gold'])[lo:hi]==b[k]['token_ids']

@pytest.mark.parametrize('bad,q,ok',[(-.0001,-.03,True),(-.07,-.0301,False),(0,.01,False),(.01,-.02,False)])
def test_gate(bad,q,ok):
    from scripts.experiments.grounded42.transfer import decision
    # A comparison against an equal-length reminder is separately recorded.
    k=decision({'evolve-state':dict(fault=dict(mean=bad),question=dict(mean=q)),
        'evolve-general':dict(fault=dict(mean=.1,ci=[-.2,.3]))})
    assert k['formal']==ok and not k['ci_below_general'] and not k['lowers_vs_general']
    assert not decision({'evolve-state':dict(question=dict(mean=1.)),'evolve-general':{}})['formal']

def test_readouts_use_the_original_token_boundaries():
    from scripts.experiments.grounded42.transfer import measure
    u={'target':{'lp':[-4.,-1.,-2.]},'sample':{'lp':[-10.,-2.,-3.,-5.]}}
    w=dict(good=dict(start=0,end=2),bad=dict(start=1,end=3))
    x=measure(u,w)
    assert x['fault']==-2.5 and x['first']==-2. and x['question']==-2.5 and x['target']==pytest.approx(-7/3)
    assert x['mass']==pytest.approx(np.exp(-2.))
    assert 'first' not in measure(u,dict(w,bad=None))

def test_retrieval_ties_labels_and_scope():
    from scripts.experiments.grounded42.retrieve import choose
    from scripts.experiments.grounded42.long_check import rank
    a=dict(old='15',time='2021-05-06',visible=1,ok=True,lex=.2,semantic=.1,admit=False)
    b=dict(a,old='2',time='2021-05-05',ok=False,visible=2,semantic=.9,lex=.7,admit=False)
    c=dict(a,old='12',visible=None,semantic=.9,admit=True)
    d=dict(c,old='9',ok=False)
    for fn in (choose,rank):
        assert fn([d,b,a,c],'math_card')==b and fn([d,b,a,c],'right_card')==a
        assert fn([a,c,d,b],'math_full')==d and fn([b,d,c,a],'text_full')==b
        assert fn([d,b,c],'right_full')==c and fn([b,d,c],'right_card') is None
        assert fn([a,b],'guarded') is None and fn([c,d],'first') is None
        assert fn([a,dict(b,ok=True),c,d],'math_card')['old']==b['old']
    a=read(R/'long01/summary.json')
    v=read(R/'longv01/verified.json')
    assert a['pairs']==274 and a['events']==v['positions']==25326 and v['inconsistent_selected']==0
    assert v['source']==sha(R/'long01/summary.json') and v['max_cosine_error']<1e-10
    assert sum(v['selected'].values())==1005 and v['visible_diff']==[[45,2,3],[116,2,1]]
    assert [a['groups'][k]['counts']['2'] for k in ['right_card','math_card','math_full']]==[62,72,76]

def test_reference_scope_and_token_coverage():
    from scripts.experiments.grounded42.references import cited,extract
    from scripts.experiments.grounded42.trace_ce import spans
    t='[17]【1】［10］[6] [17] [4] [555] [8] 2019'
    assert cited(t)==['1','4','6','8','10','17','555']
    prior={'17':{'正确'},'4':{'错误'},'8':{'正确','错误'},'555':{'正确'}}
    a=extract(t,'1',prior,{'6','4'},{'17','8'},set(['555']))
    assert a['current']==['1'] and a['same_time']==['6'] and a['missing']==['10']
    assert a['wrong_only']==['4'] and a['both']==['8'] and a['equal_template']==['555']
    hits,ids_seen=spans(t,dict(q='1',prior=prior,tied={'6','4'}),{'17','8'},tokenizer())
    assert len(hits)==8 and sum(h['group']=='card' for h in hits)==3
    assert [v['group'] for v in hits].count('concurrent_only')==1
    assert ids_seen==ids(t)+[EOS]
    audit=read(R/'ceaudit03/stats.json')['stages']
    assert (audit['route']['references']['outside']['nonzero'],audit['uniform']['references']['outside']['nonzero'])==(0,1229)
    assert audit['clean']['references']['outside']['positions']==0

def test_temporal_word_markers_use_latest_earlier_event_and_same_sentence():
    from scripts.experiments.grounded42.phrases import observed
    now='2021-03-28T12:00:00'
    def rec(k,when):
        return f'[{k}]\n题\n时间: {when}\n结果: 正确'
    shown=[rec(3,'2021-03-01T08:00:00'),rec(7,'2021-03-27T14:00:00')]
    text='你刚才答对了[3]，恭喜！你一眼就答出来了。再看[7]。刚才你在[9]？'
    r=observed(now,'9',shown,shown,text)
    assert len(r['refs'])==1 and r['metrics']['week'] and r['metrics']['quick']
    recent=observed(now,'9',shown,shown+[rec(3,'2021-03-28T11:59:35')],text)
    assert not recent['metrics']['day'] and recent['refs'][0]['seconds']==25
    assert not observed(now,'9',shown,shown,'刚才。试试[3]。')['metrics']['recent_link']
    with pytest.raises(AssertionError):observed(now,'9',shown,shown+[rec(3,now)],text)

def test_official_grader_cannot_view_actual_history():
    from scripts.experiments.grounded42.context_check import message,deck
    sc,_=deck.source()
    a=message(sc,'一','二');b=message(sc,'三','四')
    assert a[0]==b[0] and len(a)==2
    assert deck.digest(a)==deck.bind(sc,'二','一')
    x=read(R/'baseread01/context/proof.json')
    assert x['matched']==560 and x['api']==0
    assert x['results']['expert']['people']['tied']==41
    y=rows(R/'baseread01/context/b.jsonl')[17]
    assert y['used']['wrong_only']==['2233'] and y['history_score']==4
    assert rows(R/'baseread01/context/expert.jsonl')[17]['used']['same_time']==['1106']

def test_reading_intervention_flips_only_two_outcome_fields():
    from scripts.experiments.grounded42.recall import select,S,prepare,FORM
    panel=prepare()
    targets=rows(S/'labels.jsonl')
    d=inputs()[2]
    tags=Counter()
    assert len(panel)==len(d)==len(targets)==140
    for x,t,v in zip(panel,targets,d,strict=True):
        h=card(v)['可引用历史']
        assert x['prompts']['real']==v['public']
        used,pair=select(h,t['q'])
        assert t['used']==used and t['pair']==pair
        if pair:
            new=card(dict(v,public=x['prompts']['flip']))
            restored=new['可引用历史']
            for j in pair:
                assert restored[j][:-2]==h[j][:-2] and restored[j][-2:]!=h[j][-2:]
                restored[j]=h[j]
            assert new==card(v)
        for m,k in zip(x['tasks'],t['truth'],strict=True):
            assert 'target' not in m
            assert k['old']!=t['q'] and k['old']==m['old']
            assert k['target']==(1 if h[m['j']].endswith('正确') else -1)*(1 if m['s']=='real' else -1)
            assert m['candidates']==[ids(w)[0] for w in FORM[m['mode']][1:]]
            tags[(m['s'],m['mode'])]+=1
    assert tags=={(k,m):n for m in FORM for k,n in [('real',360),('flip',220)]}

def test_consistent_flips_and_always_positive_score_differ():
    from scripts.experiments.grounded42.recall_eval import one,averages
    toy=dict(i=1,q='42',used=[0,1],pair=[0,1],truth=[])
    for side in ('real','flip'):
        for j in [0,1]:
            toy['truth'].append(dict(s=side,mode='say',j=j,old=str(j),target=(-1)**(j+(side=='flip'))))
    for fixed,want in [(True,[.5,.5,0.,0.]),(False,[1.,1.,1.,2.])]:
        replies=[dict(v,logit=[1 if fixed else v['target'],0],logz=2.) for v in toy['truth']]
        val=averages(one(toy,dict(i=1,scores=replies),'say'))
        assert [val[k] for k in ('hit','exchanged','both','delta')]==want
    assert not averages(dict(answers=[]))
    y=averages(one(toy,dict(i=1,scores=[dict(v,logit=[0.,0.],logz=1.) for v in toy['truth']]),'say'))
    assert y['tie']==1 and y['hit']==0 and y['both']==0

def test_supplement_has_equal_length_and_no_target_based_trigger():
    from scripts.experiments.grounded42.focus import F,P,donors,ORDER,prepare
    from scripts.experiments.grounded42.adapt import LABEL,TIPS
    from scripts.experiments.grounded42.probe import selection
    locked=read(F/'locked.json');payload=prepare()
    assert locked['active']==128 and locked['lo']==3 and locked['hi']==11
    assert locked['protocol']==sha(P) and locked['primary']==sha(E/'locked.json')
    assert selection(R/'focus_smoke01')==(F,ORDER)
    assert selection(R/'probe_fit01')==(E,CONDITIONS)
    g=guides();src=rows(E/'sources.jsonl')
    for x,z,v,f,proof in zip(rows(E/'conditions.jsonl'),rows(R/'targets/matches.jsonl'),
                            rows(E/'probe.jsonl'),payload,rows(F/'links.jsonl'),strict=True):
        ls,n=donors(x,z,src,g)
        assert n==proof['clusters']==x['count']['过程'] and proof['sources']==[u['i'] for u in ls]
        assert all(u['kind']=='过程' and u['cond']==x['situation'] and u['id'].split('|')[0]!=x['id'].split('|')[0]
                   and u['cluster']!=z['cluster'] and u['q']!=z['q'] and u['topic']!=g[z['q']][0] for u in ls)
        ps=f['prompts']
        assert v==dict(f,prompts=v['prompts']) and v['prompts']['clean']==ps['clean']
        assert list(ps)==list(ORDER) and len(encode(ps['plain']))==len(encode(ps['process']))
        assert ps['process'][-1]['content']==x['prompts']['checked'][-1]['content']+'\n'+LABEL+TIPS['过程']
    assert read(R/'lookup01/plan.json')['inputs']==read(R/'lookup02/plan.json')['inputs']
    assert read(R/'lookup01/plan.json')['labels']==read(R/'lookup02/plan.json')['labels']

def test_focus_reserves_at_most_one_training_slot():
    from scripts.experiments.grounded42.focus import gate
    def fake(a=-.015,b=-.001,c=-.03):
        return {'all':dict(pairs={'process-'+k:dict(fault=dict(n=56,mean=a),question=dict(n=128,mean=c)) for k in ('state','plain')}),
                'process':dict(pairs={'process-'+k:dict(fault=dict(n=20,mean=b)) for k in ('state','plain')})}
    assert gate(True,fake())['train']=='evolve'
    assert gate(False,fake())['train']=='process'
    for args in [dict(a=0),dict(b=.1),dict(c=-.0301)]:
        assert gate(False,fake(**args))['train'] is None
    t=fake()
    t['all']['pairs']['process-plain']['fault']['mean']=0
    assert gate(False,t)['train'] is None
    t['process']['pairs']['process-state']['fault']['n']=19
    with pytest.raises(AssertionError):gate(False,t)

def test_origin_is_a_single_contiguous_window_not_a_database_join_on_qid():
    from scripts.experiments.grounded42.origin import match,FILE,FIELDS
    win=[(str(i%7),i%2,i//4) for i in range(200)]
    assert match([('0',1,1)]+win,win)==200
    with pytest.raises(AssertionError):match(win+win,win)
    changed=win.copy()
    changed[99]=('0',0,24)
    with pytest.raises(AssertionError):match(changed,win)
    src=R/'origin01';info=read(src/'verified.json')
    assert info['header']==FIELDS and sha(FILE)==info['files'][FILE.name]
    assert info['uid_match']==268
    for k,n,m in [('train',128,143),('dev',140,201)]:
        rec=info['roles'][k];f=src/(k+'.jsonl')
        assert sha(f)==rec['sha'] and rec['nonbinary']==0 and rec['same_time']==m
        assert rec['present']==n and rec['events']==200*n
        assert all(z['last_row_index']-z['first_row_index']==199 and z['right']+z['wrong']==199 for z in rows(f))

def test_qr_reproduces_saved_weight_motion_independently():
    from scripts.experiments.grounded42.attest import movement
    v=movement(R/'clean_fit01')
    assert v['layers']==196 and v['tensors']==392 and v['max_difference']<1e-7
    assert v['effective_l2']==pytest.approx(read(R/'clean_fit01/verified.json')['l2'],rel=1e-7)
    assert v['before']==START and v['after']!=v['before'] and v['factor_l2']>0

def test_opening_explicit_judgments_are_bound_to_an_earlier_attempt():
    from scripts.experiments.grounded42.opening import PHRASE,inspect,archive,key
    assert PHRASE.findall('你做过[12]，你做得很棒[1]，你之前做对过的[23]。')==['23']
    turns=archive(True)
    replies=rows(key('cleance'))
    cases=[inspect(i,x['content'],v,e) for i,((v,e),x) in enumerate(zip(turns,replies,strict=True),1)]
    only_wrong=[x for x in cases if x['stats']['only_wrong']]
    assert sum(x['stats']['start'] for x in cases)==133
    assert len(only_wrong)==18 and sum(x['stats']['wrong_with_alternative'] for x in cases)==17
    assert [x['i'] for x in only_wrong]==[x['i'] for x in rows(R/'blind02/cleance.jsonl') if 'O'in x['code']]
    assert all(all(r['time']<x['time'] and r['outcome']=='错误' for r in x['hits'][0]['records']) for x in only_wrong)
    assert [x['i'] for x in cases if x['stats']['mixed']]==[118]
    assert cases[101]['hits'][0]['q']=='4143' and cases[125]['hits'][0]['q']=='4143'
    v,e=turns[101]
    assert inspect(102,'你做对过[100000]',v,e)['stats']['unseen']
    assert not inspect(102,'你做对过[100000]',v,e)['stats']['only_wrong']

def test_judge_reasons_use_archived_id_and_exact_official_slot_zero_based():
    from scripts.experiments.grounded42.reasons import receipt,compare,mean4
    from scripts.experiments.grounded42.availability import split
    check=R/'pair03';src=R/'opinions02'
    data=rows(check/'answers.jsonl')
    rec=rows(src/'reasons.jsonl')
    assert sha(src/'reasons.jsonl')==read(src/'proof.json')['reasons']
    assert sha(check/'stats.json')==sha(R/'pair02/stats.json')==read(src/'proof.json')['stats']
    assert len(data)==len(rec)==140
    x=data[104]
    msg=rows(R/'score02/clean.jsonl')[104]
    assert msg['index']==104 and x['i']==105 and msg['id']==x['id'] and msg['slot']=='clean_104'
    t=receipt(msg['record'],msg['key'],x['clean']['scores'])
    assert t==rec[104]['records']['clean'] and '错误描述可能不准确' in t['reason']
    with pytest.raises(AssertionError):receipt(msg['record'],'other',msg['scores'])
    with pytest.raises(AssertionError):receipt(msg['record'],msg['key'],x['cleance']['scores'])
    assert mean4(x['clean'])==4.0 and mean4(x['cleance'])==2.75
    exp=rows(check/'context/expert.jsonl')
    assert Counter(split(v['metrics']) for v in exp)=={'shown':48,'tied':41,'earlier':21,'none':30}
    assert split(exp[104]['metrics'])=='tied' and exp[104]['used']['same_time']==['404']
    assert split(exp[51]['metrics'])=='shown'
    m=compare(data,'clean','cleance')
    assert m['counts']['lost/win']==18 and m['counts']['gain/loss']==4
    assert (set(m['indices']['lost/win'])&{105,52})=={105,52}
    assert m['indices']['lost/win']==compare(data,'cleance','clean')['indices']['gain/loss']
    assert sorted(sum(m['indices'].values(),[]))==[v['i'] for v in data if not v['image']]

def test_two_learning_paths_are_actual_distinct_prefixes():
    from scripts.experiments.grounded42.teaching_case import example
    x=example()
    assert x['row']==34 and x['batch']==9 and x['q']=='3257'
    assert (x['ce']['start'],x['ce']['positions'])==(53,62)
    assert (x['online']['start'],x['online']['positions'])==(18,102)
    assert x['ce']['words'][0]=='你能' and x['online']['words'][0]=='准确'
    assert x['online']['before']!=x['ce']['before']
    assert x['objective']['weight']==.5 and x['objective']['total']==pytest.approx(.752377957)

def test_locked_forward_jobs_only_install_the_device_guard_once():
    from scripts.experiments.grounded42.dispatch import serial, PORT, DEVICES
    calls = []
    seen = []
    ctl = object()
    def bind(root, port, uuid):
        assert (root, port, uuid) == (R, PORT, DEVICES[PORT])
        calls.append(root)
        return ctl
    def run(name, arms):
        assert module.connect(R, PORT, DEVICES[PORT]) is ctl
        seen.append((name, arms))
    module = SimpleNamespace(connect=bind, run=run)
    jobs = [('recall_smoke01', ['start']), ('recall_fit01', ['start'])]
    serial(module, jobs)
    assert seen == jobs and calls == [R] and module.connect is bind
    with pytest.raises(AssertionError):
        serial(module, jobs * 2)
    module.run = lambda *_: module.connect(R, PORT, 'wrong')
    with pytest.raises(AssertionError):
        serial(module, jobs)
    assert module.connect is bind and calls == [R]


def test_handoff_uses_the_actual_bridge_root_and_validates_both_directions(tmp_path):
    from scripts.experiments.grounded42.idle import files, UUID
    import json
    root = tmp_path / R.name
    job = root / 'clean_fit01'
    p = job / 'payload'
    p.mkdir(parents=True)
    def write(path, data):
        path.write_text(json.dumps(data), encoding='utf8')
    for dest in (job/'send.tgz', job/'return.tar', job/'verified.json', p/'input', job/'output'):
        dest.write_bytes(b'fixture')
    dest = read(R/job.name/'launched.json')['remote']
    write(p/'bind.json', dict(uuid=UUID, sha={'input':sha(p/'input')}))
    write(job/'returned.json', dict(source=dest, archive=sha(job/'return.tar'), files={'output':sha(job/'output')}, exit=0))
    launch = dict(command=UUID, remote=dest, sha=sha(job/'send.tgz'))
    write(job/'launched.json', launch)
    assert list(files(root)) == [job.name]
    write(job/'launched.json', dict(launch,remote=dest.replace('adaptive_', '')))
    with pytest.raises(AssertionError):files(root)
    write(job/'launched.json', launch)
    for dest in [job/'return.tar', job/'output', p/'input', job/'send.tgz']:
        dest.write_bytes(b'changed')
        with pytest.raises(AssertionError):files(root)
        dest.write_bytes(b'fixture')


def test_same_event_join_checks_real_reply_question_record_and_sign():
    from scripts.experiments.grounded42.link_recall import cohort, align, tally
    from scripts.experiments.grounded42.recall_eval import readout
    events = cohort()
    assert len(events)==140 and sorted(set(t['old'] for t in events if t['i'] in (102,126)))==['4143']
    target = events[101]
    assert target['paired'] and target['sign']==-1
    def trial(v,flip):
        return dict(id='4143', real=readout(dict(logit=v,logz=3),-1),
                    flip=readout(dict(logit=flip,logz=3),1),both=int(v[1]>v[0] and flip[0]>flip[1]))
    a = trial([1,2],[2,1])
    b = trial([1,1],[2,1])
    probe = dict(i=102,q='4144',answers=[a])
    assert align(target,probe)==a
    assert align(target,dict(probe,answers=[b]))==b
    with pytest.raises(AssertionError):align(events[125], probe)
    with pytest.raises(AssertionError):align(dict(target,q='4143'),probe)
    with pytest.raises(ValueError):align(dict(target,old='4142'),probe)
    with pytest.raises(AssertionError):align(dict(target,sign=1),probe)
    with pytest.raises(AssertionError):align(target, dict(probe,answers=[dict(a,both=0)]))
    totals=tally([dict(say=a,record=b),dict(say=b,record=a),dict(say=a,record=a)])
    assert totals['combination']=={'10':1,'01':1,'11':1,'00':0}
    assert totals['say']['both']==2 and totals['say']['tie']==1

def test_archived_disputed_phrases_are_real_old_ce_positions():
    from scripts.experiments.grounded42.demo_trace import build, trace
    data,stat=build()
    assert stat['tokens']==202 and stat['original']=={'joint':202,'ce':202}
    assert stat['both']==17 and stat['short']==14
    assert stat['active_revised']==stat['total_revised']==1303
    assert sum(stat['risk'].values())==17
    row=next(t for t in data if t['i']==72)
    pos=row['online']['position']
    assert (row['batch'],row['original']['start'],row['original']['end'])==(18,20,31)
    assert (pos['words'],pos['start'],pos['end'],pos['active'])==('通过奇偶数构造了',10,15,6)
    assert row['original']['text'] not in row['target']
    old=rows(J/'b02/result/rollouts.jsonl')[45]
    simple=rows(R/'rawce_fit01/result/rollouts.jsonl')[45]
    d=next(t for t in data if t['i']==46)
    assert trace(d['old_target'],d['original']['text'],old,simple)==d['original']
    with pytest.raises(AssertionError):
        trace(d['old_target'],d['original']['text'],dict(old,weight=.50001),simple)
    with pytest.raises(AssertionError):
        trace(d['old_target'],d['original']['text'],old,dict(simple,tokens=simple['tokens'][1:]))

def test_server_queue_uses_original_wait_card_once_before_worker(tmp_path,monkeypatch):
    from scripts.experiments.grounded42.line import ship,guard,queued,command,WHERE,UUID,inspect_transport
    assert inspect_transport()
    monkeypatch.setattr(ship,'WHERE',WHERE)
    monkeypatch.setattr(ship,'ssh',lambda s:'fixture')
    monkeypatch.setattr(ship,'scp',lambda *a:None)
    monkeypatch.setattr(ship,'identity',lambda:'')
    for k,worker in [('focus','probe_gpu'),('probe','probe_gpu'),('math','deterministic'),('recall','recall_gpu')]:
        p=tmp_path/(k+'_smoke01')
        (p/'payload').mkdir(parents=True)
        cmd,limit=command(ship,'ADAPTER',k)
        assert ('ADAPTER' in cmd)==(k in ('math','recall'))
        assert '-B -u '+worker+'.py' in cmd and 'flock' not in cmd
        dest=queued(p,p/'payload',cmd,limit,wait_card=UUID)
        assert dest==WHERE+'/'+p.name
        text=(p/'payload/launch.sh').read_text('utf8')
        guard(text,cmd)
        with pytest.raises(AssertionError):guard(text.replace(UUID,'another',1),cmd)
        with pytest.raises(AssertionError):guard(text+'flock -n 9',cmd)
        with pytest.raises(AssertionError):guard(text.replace('AUTO_POWEROFF=0','AUTO_POWEROFF=1'),cmd)
    with pytest.raises(AssertionError):command(ship,'ADAPTER','unrelated')

def test_extra_word_matches_do_not_count_preexisting_phrases_or_future_words():
    from scripts.experiments.grounded42.teacher_use import ends_after_new_text, detail, state_diff, gap
    base=[11,12,13,14];full=[11,12,13,14,15,16,17]
    seq=[11,12,13,14,15,16,18]
    assert ends_after_new_text(base,full,seq,0,7,4)==[False]*4+[True,True,False]
    assert ends_after_new_text(base,full,seq,3,7,4)==[False,True,True,False]
    assert ends_after_new_text(base,base,seq,1,6,3)==[False]*5
    info=detail([True,False,True],[.2,.1,.8])
    assert info['overlap']['contribution']==pytest.approx(1/3)
    assert info['rest']['contribution']==pytest.approx(.1/3)
    assert detail([False],[.2])['overlap']['mean'] is None
    assert gap([0,0],[3,4]) is None
    assert gap([1,2],[3,4])==.25
    a=dict(eligible=[1,5],recent=[[0,3],[0,1],[1,1]],leaf=[0,0])
    b=dict(eligible=[3,5],recent=[[2,3],[0,1],[1,1]],leaf=[1,2])
    v=state_diff(a,b)
    assert v['leaf_availability_changed'] and v['recent_gap']==pytest.approx(.4)
    assert v['leaf_gap'] is None and not v['same_leaf_history']


def test_unweighted_and_paired_teacher_readouts_reproduce_locked_student_order():
    from scripts.experiments.grounded42.teacher_use import bundle, aggregate
    records,panel=bundle('probe_fit01','check01')
    summary=aggregate(records,panel)
    assert summary['state']['changed']['n']==101 and summary['state']['different_leaf']['n']==70
    assert summary['state']['changed']['swap']['positive']==50
    assert summary['state']['changed']['swap']['negative']==51
    assert summary['lexical']['4']['overlap']['tokens']==476 and summary['lexical']['4']['rest']['tokens']==2265
    assert records[11]['other']==25 and records[11]['gap']['own']==[0,1] and records[11]['gap']['substitute']==[3,5]
    assert summary['main']['mean']==pytest.approx(.3914,abs=.00005)
    t=read(R/'casebase01/example.json')
    assert t['row']==34 and t['online']['words'][0]=='准确'
    assert t['probability']['clean'][0]==pytest.approx(.047006568)
    assert t['probability']['evolve'][0]==pytest.approx(.04675093)
    assert list(t['probability'])==list(CONDITIONS)


def test_receipt_matches_raw_positions_and_development_ledger():
    from scripts.experiments.grounded42 import receipt
    if not (R/'delivery01/verified.json').is_file():
        pytest.skip('Native report archive is not present')
    p=receipt.forward()
    assert p['positions']==173530 and p['eligible']==56
    assert p['means']['bad']>0 and abs(p['means']['swap'])<.001
    d=receipt.dev()
    assert [d[g]['no_evidence'] for g in ('b','clean','cleance')]==[63,28,0]
    assert [d[g]['wrong_sign'] for g in ('b','clean','cleance')]==[5,5,18]
    assert receipt.report()['inputs']==35
    assert receipt.citations()['links']>=150


def test_receipt_refuses_cross_run_and_changed_probabilities(monkeypatch):
    from scripts.experiments.grounded42 import receipt
    if not (R/'delivery01/verified.json').is_file():
        pytest.skip('Native report archive is not present')
    def stale(key):
        if key=='opinions05/proof.json':
            return {**read(R/key),'source':'pair03'}
        return read(R/key)
    monkeypatch.setattr(receipt,'obj',stale)
    with pytest.raises(AssertionError):
        receipt.dev()
    original=receipt.records
    def altered(key):
        for row in original(key):
            if key.endswith('measurements.jsonl') and row['i']==1:
                row['conditions']['math']['sample']['lp'][2]+=.001
            yield row
    monkeypatch.setattr(receipt,'records',altered)
    with pytest.raises(ValueError):
        receipt.forward()

def test_history_control_matches_only_nonlater_distinct_peers():
    from scripts.experiments.grounded42.history_swap import choose
    def v(u,j,t):
        return dict(u=u,q='1009',j=j,t='2021-04-'+t,k=3)
    own=v(0,8,'23')
    peers=[v(4,7,'23'),v(0,3,'02'),v(8,1,'25'),v(12,12,'01'),v(12,11,'01'),v(12,3,'02')]
    assert choose(own,peers)==[peers[0],peers[4]]
    with pytest.raises(AssertionError):
        choose(own,[v(1,3,'23')])
    with pytest.raises(AssertionError):
        choose(own,[dict(peers[0],q='1010')])


def test_history_scores_match_ledger_and_marginal_controls():
    from scripts.experiments.grounded42.history_swap import losses
    from scripts.experiments.grounded42.history_check import accuracy
    import math
    assert losses(.8,1)==pytest.approx((-math.log(.8),.04))
    assert losses(.8,0)==pytest.approx((-math.log(.2),.64))
    assert accuracy(0,[.1,.9])==1 and accuracy(0,[.9,.1])==0 and accuracy(1,[.2,.2])==.5
    f=R/'historycheck01'
    if not (f/'verified.json').exists():pytest.skip('Timing replay not archived')
    report=read(f/'verified.json')
    assert all(sha(f/key)==h for key,h in report['hashes'].items())
    assert report['checks']['checked']==14651 and report['checks']['pairs']==24432
    assert report['ranking']['n']==6783 and report['ranking']['B']['right']==4854
    assert report['ranking']['A']['pairs']==.5
    assert report['scope']['all']['main']['gap']==pytest.approx(.0375798664)
    assert report['scope']['all']['rate']['gap']==pytest.approx(.03663,abs=.00001)
    assert report['teacher']['not_strict']['n']==33


def test_history_swap_removing_a_student_also_excludes_them_as_donor():
    from scripts.experiments.grounded42.history_swap import drops,losses
    values=[]
    for i in range(128):
        donors=[dict(donor=1,p=dict(main=.9))] if i else []
        values.append(dict(ix=i,student=i+1,cluster=str(i//2),donors=donors,target=1,original=losses(.5,1)))
    v=drops(values)
    assert v['primary']<0 and v['student']['1']==0
    assert all(v['student'][str(j)]<0 for j in range(2,129))


def test_strict_lookup_recomputes_time_windows_before_recipient_and_provider():
    from scripts.experiments.grounded42.two_questions import cutoff_summary
    def item(j,t,c):
        return dict(t=t,j=j,cluster=c,k=1,y=int(j%2==1),q='x',math=None,leaves=['triangle'])
    example=dict(cur=item(99,12,'cur'),h=[item(j,j,c) for j,c in enumerate(
        ['old','old','next','cur','third','fourth','fifth','later','latest'],1)])
    f=cutoff_summary(example,item(90,7,'cur'))
    assert f['positions']==[1,3,5,6] and f['dates']==[3,5,6]
    assert f['eligible']==[3,4] and f['leaf']==[3,4]
    assert f['recent']==[[1,1],[1,1],[0,1]]
    assert cutoff_summary(example,item(100,17,'cur'))['boundary']==12
    with pytest.raises(AssertionError):
        cutoff_summary(example,item(99,8,'other'))


def test_numeric_depth_delta_is_directional_and_not_prompt_length():
    from scripts.experiments.grounded42.two_read import compute_depth,value
    from scripts.experiments.grounded42.two_questions import percentage,single_number
    assert str(percentage(dict(eligible=[112,191])))=='59.2'
    assert str(percentage(dict(eligible=[136,177])))=='76.9'
    assert value(dict(own_pct='40.0',other_pct='80.0'),.2,-.1)==pytest.approx(.3)
    assert value(dict(own_pct='80.0',other_pct='40.0'),-.1,.2)==pytest.approx(.3)
    with pytest.raises(AssertionError):
        value(dict(own_pct='40.0',other_pct='40.0'),.2,-.1)
    data={}
    for k,a in [('clean',-.3),('own',-.3),('peer',-.6),('explicit',-.3),('explicit_peer',-.8)]:
        data[k]={'sample':{'lp':[a,a]},'target':{'lp':[-.4]}}
    result=compute_depth(dict(own_pct='50.0',other_pct='85.0'),data)
    assert result['implicit']==pytest.approx(.3)
    assert result['explicit']==pytest.approx(.5)
    assert result['extra']==pytest.approx(.2)
    p=[dict(role='user',content='平滑后的累计正确率为50.0%')]
    q=[dict(role='user',content='题已更换，平滑后的累计正确率为60.0%')]
    with pytest.raises(AssertionError):
        single_number(p,q,'50.0','60.0')


def test_strict_all_128_inputs_no_future_history_or_tag_leakage():
    from scripts.experiments.grounded42.two_read import agreement,INPUT
    if not (INPUT/'verified.json').is_file():
        pytest.skip('No follow-up template yet')
    result=agreement()
    assert result['strict']==128 and result['corrected']==33
    assert result['dropped']==240 and result['forward']==0 and result['changed_numbers']==101
    p=rows(INPUT/'inputs.jsonl')
    assert len(set(r['q'] for r in p))==57
    assert p[11]['dropped']==[] and len(p[51]['dropped'])==20
    assert p[11]['own_pct']=='59.2' and p[11]['other_pct']=='76.9'
    assert all(r['other_state']['dates'][-1]<min(r['original_cutoff'],r['donor_cutoff']) for r in p)
    for r in rows(INPUT/'depth/probe.jsonl'):
        assert r['sample']!=r['target'] and r['focus']['sample']==r['focus']['target']
        assert all(tokenizer().decode(r[side]) not in str(r['prompts']) for side in ('target','sample'))

def test_teaching_pack_keeps_the_original_zero_update_worker(tmp_path):
    from scripts.experiments.grounded42 import two_batch,probe,line
    if not (R/'strictpack01/verified.json').exists():
        pytest.skip('No offline package on this machine')
    v=read(R/'strictpack01/verified.json')
    assert v['dry'] and not v['launched'] and v['gpu']==0
    assert v['worker']['probe_gpu.py']==sha(SRC/'probe_gpu.py')
    for kind in ('relation','depth'):
        pilot=tmp_path/(kind+'_smoke31')
        full=tmp_path/(kind+'_fit31')
        a=two_batch.bind(pilot,line.UUID)
        b=two_batch.bind(full,line.UUID)
        assert a['lock']==b['lock'] and a['smoke'] and not b['smoke']
        assert rows(full/'payload/probe.jsonl')[:4]==rows(pilot/'payload/probe.jsonl')
        assert sha(full/'payload/probe.jsonl')==read(two_batch.selected(full)[0]/'locked.json')['probe']
        with pytest.raises(AssertionError):
            two_batch.check(pilot)
        with pytest.raises(AssertionError):
            two_batch.prepare(full,[])
        (full/'payload/probe.jsonl').write_text('{}','utf8')
        with pytest.raises(AssertionError):
            two_batch.bind(full,line.UUID)
    with pytest.raises(ValueError):
        two_batch.selected(tmp_path/'state_fit31')


def test_teaching_transport_guard_preserves_original_pins_and_does_not_run():
    from scripts.experiments.grounded42 import two_batch,line
    old=line.inspect_transport()
    start=line.prepare
    with two_batch.guard_controls():
        extra=line.inspect_transport()
        assert extra.items()>=old.items()
        assert str(SRC/'two_batch.py') in extra and line.prepare is two_batch.prepare
        assert str(SRC/'two_questions.py') in extra and str(SRC/'two_read.py') in extra
        assert extra[str(SRC/'two_batch.py')]==sha(SRC/'two_batch.py')
    assert line.inspect_transport()==old and line.prepare is start

def test_replacement_card_pins_only_the_new_generation():
    from scripts.experiments.grounded42 import resume,line,focus,probe,attest
    if not resume.RETIRED.exists():
        pytest.skip('Interrupted launch evidence unavailable')
    receipt=resume.evidence()
    assert not receipt['claimed_done'] and not receipt['results'] and receipt['queue_id']==302837
    assert resume.OLD!=resume.GPU and line.UUID==resume.OLD
    initial=(focus.verify,attest.verify)
    with resume.rebound():
        assert line.UUID==resume.GPU==probe.DEVICES[21592]
        assert resume.DEVICES[21592]==resume.OLD
        assert resume.validate_lineage(R/'probe_fit01')==resume.OLD
        assert all(resume.validate_lineage(R/k)==resume.OLD for k in resume.PRIOR)
        assert str(resume.RETIRED) in line.inspect_transport()
        with pytest.raises(AssertionError):
            resume.validate_lineage(resume.RETIRED.parent/'focus_smoke01')
        with pytest.raises(AssertionError):
            resume.validate_lineage(R/'focus_smoke01')
    assert line.UUID==resume.OLD and probe.DEVICES[21592]==resume.OLD
    assert initial==(focus.verify,attest.verify)

def test_head_kl_coefficient_is_the_forward_kl_not_the_ce_mask():
    from scripts.experiments.grounded42 import head_weight as hw
    for n in (1,4,8,9,102,192):
        for scalar in (.5, .5000000298023224):
            real=hw.coefficients(n,scalar)
            expected=torch.ones(n,dtype=torch.float64)
            expected[:8]=3
            expected*=scalar/(4*expected.sum())
            assert np.allclose(real,expected.numpy(),rtol=1e-12,atol=0)
            assert real.sum()==pytest.approx(scalar/4)
            if n>8:
                assert real[7]==pytest.approx(3*real[8])
                assert real[8]/(scalar/(4*n))==pytest.approx(n/(n+16))
    with pytest.raises(AssertionError):hw.coefficients(0)
    with pytest.raises(AssertionError):hw.coefficients(22,.51)
    if (R/'clean_fit01/payload/code.zip').is_file():
        result=hw.proof()
        assert not result['teacher_grad'] and max(result['checks'].values())<5e-8


def test_head_weight_reproduces_existing_held_prefix_readout():
    from scripts.experiments.grounded42 import head_weight as hw
    if not (R/'check01/stats.json').is_file():pytest.skip('Optional zero-update replay unavailable')
    annotations=rows(R/'positions01/where.jsonl')
    records=hw.analysis('probe_fit01')
    base=read(R/'check01/stats.json')['panel']['all']['pairs']
    assert len(annotations)==len(records)==128
    for x,y in zip(annotations,records,strict=True):
        assert x['i']==y['i'] and x['risk']==y['risk'] and bool(x['bad'])==bool(y['n'])
        if x['bad']:
            assert x['bad']['begin']==y['start'] and x['bad']['length']==y['n']==y['positive']
            assert x['bad']['head']==bool(y['early'])
    panel=hw.summarize(records)
    assert (panel['head_spans'],panel['spans'],panel['head_tokens'],panel['positions'])==(7,56,14,327)
    for k,v in panel['change'].items():
        assert v['first_probability']['mean']==pytest.approx(base[k]['mass']['mean'],abs=1e-11)
        assert v['span_logp']['mean']==pytest.approx(base[k]['fault']['mean'],abs=1e-11)
    assert all(r['ratio']==pytest.approx(r['length']/(r['length']+16)) for r in records if r['n'] and not r['early'])


def test_two_card_returns_do_not_consider_queued_packets_results(monkeypatch):
    from scripts.experiments.grounded42 import resume, returned_generations as rg
    if not resume.RETIRED.exists():pytest.skip('No interruption archive')
    assert resume.evidence()['status']=='interrupted_before_acquire'
    original=rg.one(R/'probe_smoke01')
    assert original['uuid']==resume.OLD and original['exit']==0
    # Only the original packet has an unambiguous launch receipt. Hide the local output to simulate a pending run.
    real=type(R).exists
    monkeypatch.setattr(type(R),'exists',lambda f:False if f==R/'probe_smoke01/returned.json' else real(f))
    with pytest.raises(AssertionError,match='Not collected'):rg.one(R/'probe_smoke01')

def test_replacement_scoring_requires_exact_dry_run_and_budget(tmp_path,monkeypatch):
    from scripts.experiments.grounded42 import grade_return as grade
    from contextlib import nullcontext
    d=tmp_path/'content'
    d.mkdir()
    (d/'math.jsonl').write_text('validated','utf8')
    budget=[(423,3)]
    stages=[]
    def score(out,arms,scoring):
        stages.append((out.name,arms,scoring))
        grade.dump(out/'schedule.json',dict(arms=arms,left=140,inputs={'math':sha(d/'math.jsonl')}))
        grade.dump(out/'verified.json',dict(scoring=scoring,job_plan=sha(out/'schedule.json')))
    monkeypatch.setattr(grade,'R',tmp_path)
    monkeypatch.setattr(grade,'hidden',lambda:None)
    monkeypatch.setattr(grade,'audit',lambda b,a:dict(blind=b))
    monkeypatch.setattr(grade.resume,'rebound',nullcontext)
    monkeypatch.setattr(grade.judge,'D',d)
    monkeypatch.setattr(grade.judge,'stage',score)
    monkeypatch.setattr(grade.judge,'check_budget',lambda:budget[0])
    monkeypatch.setattr(grade.judge,'config',lambda:None)
    call=lambda tag:grade.stage('score',tag,'blind03','math')
    with pytest.raises(AssertionError):call('score01')
    grade.stage('dry','dry01','blind03','math')
    assert len(stages)==1 and not stages[-1][2]
    budget[0]=(424,4)
    with pytest.raises(AssertionError):call('score02')
    budget[0]=(423,3)
    (d/'math.jsonl').write_text('changed','utf8')
    with pytest.raises(AssertionError):call('score03')
    (d/'math.jsonl').write_text('validated','utf8')
    call('score04')
    assert stages==[('dry01',['math'],False),('score04',['math'],True)]

def test_one_token_teacher_input_is_an_old_record_with_no_leak():
    from scripts.experiments.grounded42 import modal
    if not (modal.HERE/'locked.json').exists():pytest.skip('Optional same-prefix audit not staged')
    proof=modal.prepare(modal.HERE,False)
    assert proof['api']==proof['dev']==proof['training']==0
    x=rows(modal.HERE/'probe.jsonl')
    original=rows(modal.OLD/'payload/probe.jsonl')
    review=rows(modal.HERE/'review.jsonl')
    assert len(x)==128 and len({v['old'] for v in review})==85
    assert sum(v['verified'] for v in review)==99
    for t,y,v in zip(x,original,review,strict=True):
        assert t['prompts']==y['prompts'] and t['i']==y['i']==v['i']
        assert v['old']!=v['q'] and v['prior'].startswith('['+v['old']+']')
        assert v['attributed'].replace('当时','可以')==v['proposed']
        assert [(j,s,a) for j,(s,a) in enumerate(zip(t['sample'],t['target'],strict=True)) if s!=a]==[(v['position']-1,101075,73670)]
    for step in ('当时能算','你用过','m。','[1]',''):
        with pytest.raises(AssertionError):modal.two('159',step)


def test_modal_measure_uses_next_token_common_prefix_and_checks_unchanged_tail():
    from scripts.experiments.grounded42.modal_read import decompose
    from copy import deepcopy
    t=dict(sample=[1,2,101075,3],target=[1,2,73670,3],focus={'sample':2,'target':2})
    def item(prob):
        return dict(first=4,last=7,lp=prob,log_z=[3]*4,token_logit=[p+3 for p in prob])
    v=dict(prompt=list(range(5)),sample=item([-2,-1,-4,-1]),target=item([-2,-1,-1,-2]))
    z=decompose(t,v,3)
    assert z['full']==2 and z['word']==3 and z['rest']==-1
    assert z['possible']>z['attributed']
    for key in ('lp','log_z','token_logit'):
        w=deepcopy(v)
        w['target'][key][1]+=1
        with pytest.raises(AssertionError):decompose(t,w,3)
    t['sample'][-1]=12
    with pytest.raises(AssertionError):decompose(t,v,3)


def test_modal_batch_preserves_base_transport_after_context():
    from scripts.experiments.grounded42 import modal_batch,modal,resume,line,two_batch
    if not (R/'canpack01/verified.json').is_file():pytest.skip('Optional input binding unavailable')
    before=two_batch.selected,two_batch.check,line.prepare,line.UUID
    with modal_batch.bindings():
        assert line.UUID==resume.GPU
        for name in modal.NAMES:assert two_batch.selected(R/name)==(modal.HERE,modal.GROUPS)
        with pytest.raises(AssertionError):two_batch.selected(R/'probe_fit01')
        assert read(R/'canpack01/verified.json')['transport']==line.inspect_transport()
    assert before==(two_batch.selected,two_batch.check,line.prepare,line.UUID)


def test_early_teacher_comparison_reproduces_original_readout():
    from scripts.experiments.grounded42 import process_opening
    if not (R/'early01/verified.json').exists():pytest.skip('Optional opening contrast unavailable')
    data=process_opening.sample('focuscheck01')
    assert data==rows(R/'early01/rows.jsonl')
    assert sum(r['prefix'] is not None for r in data)==56
    assert sum(r['same_start'] for r in data)==26
    assert process_opening.group(data)==read(R/'early01/verified.json')['groups']['all']
