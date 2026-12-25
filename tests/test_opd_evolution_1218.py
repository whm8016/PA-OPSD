"""Checks independent of GPU & semantic review, including two intentional negative controls."""
import unittest,types,hashlib,json
from pathlib import Path
from scripts.experiments.opd_evolution_research import common as c
from scripts.experiments.opd_evolution_research import bank,score,endpoint,partition,prepare_train
class Offline(unittest.TestCase):
    def test_math(self):
        ds=bank.bank()
        self.assertEqual(len(ds),72)
        self.assertEqual(len(bank.REASON),12)
        for z in ds.values():
            self.assertEqual(z['check'][0],z['check'][1])
            self.assertNotEqual(z['check'][0],z['check'][2])
        with self.assertRaises((ValueError,KeyError)):bank.evaluate('abs(-1)')
    def test_q_weight(self):
        vals=[dict(q=q,cluster='a',diff=v) for q,v in [('1',2),('1',0),('2',3)]]
        st=score.paired(vals,['diff'],200)
        self.assertEqual(st['mean']['diff'],2)
        self.assertEqual(st['ci95']['diff'],[2,2])
        self.assertEqual(st['questions'],2)
        self.assertEqual(score.category(-1,.3),'wr')
        self.assertEqual(score.category(.1,0),'rt')
    def test_class(self):
        y=endpoint.LABEL
        self.assertEqual(endpoint.measure(y,y)['macro'],1)
        m=endpoint.measure(y,y[:-1]+[None])
        self.assertEqual((m['n'],m['empty'],m['matrix'][-1][-1],m['macro']),(4,1,1,.75))
        with self.assertRaises(AssertionError):endpoint.measure(y,y[:-1])
    def test_components(self):
        groups=partition.component({1:{'a'},2:{'c'},3:{'b'},4:{'b','c'},5:{'a','b'}})
        self.assertEqual(len(groups),1)
        self.assertEqual(groups[0][1],{1,2,3,4,5})
    def test_demonstrations(self):
        d=prepare_train.demos()
        self.assertEqual(len(d),32)
        for v in d.values():
            self.assertEqual(v['target'][-1],151645)
            self.assertEqual(c.decode(v['target'][:-1]),v['example'])
            self.assertEqual(c.decode(v['target'][:v['cut']]),v['step'])
            self.assertEqual(c.decode(v['target'][v['cut']:-1]),v['ask'])

    def test_development_references(self):
        from scripts.experiments.opd_evolution_research import witness
        import csv
        qa=list(csv.DictReader((c.DATA/'development_checks.psv').read_text('utf8').splitlines(),delimiter='|'))
        self.assertEqual({r['q'] for r in qa},set(witness.verify()))
        self.assertEqual(len(qa),63)
    def test_schedule(self):
        from scripts.experiments.opd_evolution_research.study import schedule
        before=[dict(idx=i) for i in range(32)]
        for seed in [42,314]:
            a=schedule(before,seed,4,1)
            self.assertEqual(len(a),8)
            self.assertEqual(sorted(i for g in a for i in g['ids']),list(range(32)))
            self.assertEqual(a,schedule(before[::-1],seed,4,1))
            self.assertNotEqual(a,schedule(before,seed+10000,4,1))
    def test_measurement_is_not_teaching(self):
        from scripts.experiments.opd_evolution_research.facts import features
        from scripts.experiments.opd_evolution_research.public_read import audit
        raw=dict(empty=False,k='empty',ended=False)
        self.assertEqual(features(raw,'C')['finished'],0)
        self.assertEqual(features(raw,'CL')['ok'],0)
        self.assertEqual(features(raw,'B')['error'],1)
        self.assertEqual(features(raw,'O')['ok'],0)
        self.assertTrue(audit('你做过[326]，已经掌握。',[dict(q='326')])['mastery'])
        self.assertTrue(audit('你做过[325]，已经掌握。',[dict(q='326')])['uncited'])
        with self.assertRaises(AssertionError):features(raw,'CR')
    def test_switches(self):
        from scripts.experiments.opd_evolution_research.matrix import views
        for a,b in [('A','B'),('B','A')]:
            d=dict(prompts={'A':[1],'B':[2]},aliases={'J':a})
            z=views(d)
            self.assertIs(z['J'],d['prompts'][a])
            self.assertIs(z['X'],d['prompts'][b])

class Gradient(unittest.TestCase):
    def test_live_math(self):
        import torch
        from scripts.experiments.action_distillation.v3 import action_kl
        from scripts.experiments.opd_evolution_research.tutor_steps import full_logits,check_grad
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config=types.SimpleNamespace(vocab_size=17)
                self.table=torch.nn.Embedding(17,17)
            def forward(self,input_ids,use_cache=False):
                z=self.table(input_ids).cumsum(1)
                return types.SimpleNamespace(logits=z)
        torch.manual_seed(42)
        teacher=Tiny().eval().requires_grad_(False);model=Tiny()
        base=teacher.table.weight.detach().clone()
        prev=model.table.weight.detach().clone()
        p=[1,2,3];t=[4,5,1,2,3];d=[7,8,14,16];y=[8,11,16]
        opt=torch.optim.SGD(model.parameters(),lr=.05)
        z=full_logits(model,p,d)
        self.assertEqual(len(z),len(d))
        allrows=model(torch.tensor([p+d])).logits[0]
        self.assertTrue(torch.equal(z,allrows[len(p)-1:-1]))
        self.assertFalse(torch.equal(z,allrows[len(p):]))
        q=torch.tensor(d)
        z.retain_grad();(torch.nn.functional.cross_entropy(z,q)*.125).backward()
        self.assertEqual(check_grad(z,q,.125,False)['active'],len(d))
        with self.assertRaises(AssertionError):check_grad(z,q,.25,False)
        a=full_logits(model,p,y);ref=full_logits(teacher,t,y)
        a.retain_grad();(action_kl(a,ref)*.125).backward()
        self.assertEqual(check_grad(a,ref,.125,True)['active'],len(y))
        # The last EOS is a target, never an input to the forward.
        self.assertEqual(model.table.weight.grad[16].abs().sum().item(),0)
        self.assertIsNone(teacher.table.weight.grad)
        opt.step()
        self.assertTrue(torch.equal(teacher.table.weight,base))
        self.assertFalse(torch.equal(model.table.weight,prev))
    def test_heldout_lesson_strict(self):
        from scripts.experiments.opd_evolution_research.admit import check
        baseline=dict(unsupported=5,joint_ok=7,error=3)
        t=dict(neutral=baseline.copy(),lesson=dict(unsupported=4,joint_ok=8,error=3))
        t['continue']=dict(unsupported=6,joint_ok=6,error=4)
        self.assertTrue(check(t))
        for k,n in [('unsupported',5),('joint_ok',7),('error',4)]:
            fail=t|dict(lesson=t['lesson']|{k:n})
            self.assertFalse(check(fail))
        t['continue']['error']=2
        self.assertFalse(check(t))
    def test_evidence_seal(self):
        from scripts.experiments.opd_evolution_research.admit import parse_claims
        import io
        m={'sha':'locked'}
        x=[{'answers':{'0':'你已经\n掌握了这一步。','1':'怎么想呢？'}}]
        def do(s):
            class View:
                def read_text(self,_):return s
            return parse_claims(View(),m,x)
        self.assertEqual(do('locked\n0 F/已经掌握 P'),{0:'已经掌握',1:''})
        for text in ('open\n0 F/已经掌握 P','locked\n0 P','locked\n0 P F/掌握',
                     'locked\n0 F P','locked\n0 P P\n0 P'):
            self.assertRaises(AssertionError,do,text)
    def test_public_fact_indicators(self):
        from scripts.experiments.opd_evolution_research.public_read import audit
        r=audit('再看[931]、[38] 和【123】。怎么做？',[dict(q='931')],'38')
        self.assertTrue(r['history_ref'] and r['self_ref'] and r['uncited'])
        self.assertTrue(r['one_q'] and not r['mastery'])
        self.assertFalse(audit('[38]',[],'38')['uncited'])
    def test_focused_paired_statements(self):
        from scripts.experiments.opd_evolution_research.focus import choices,readbank
        from collections import Counter
        data=readbank(c.DATA/'focus.psv')
        self.assertEqual(len(data),28)
        for r in data.values():
            for order in [0,1]:
                y,t=choices(r,order)
                pos,neg=[c.decode(y[j]) for j in (t,1-t)]
                self.assertEqual(len(y[0]),len(y[1]))
                self.assertEqual(Counter(pos),Counter(neg))
                self.assertIn('应当说“'+r['true']+'”',pos)
                self.assertIn('应当排除“'+r['false']+'”',pos)
                self.assertIn('应当说“'+r['false']+'”',neg)
                self.assertIn('应当排除“'+r['true']+'”',neg)
    def test_upstream_content_offline(self):
        from scripts.experiments.opd_evolution_research.content_deck import source,bind
        from unittest.mock import patch
        with patch('socket.socket.connect',side_effect=AssertionError('No network')):
            sc,ref=source()
            a,b='一步','另一步'
            self.assertEqual(len(ref),140)
            self.assertNotEqual(bind(sc,a,b),bind(sc,b,a))
            self.assertIsNone(bind(sc,'',b))
            self.assertEqual(sc._norm_text('  甲\n 乙  '),'甲 乙')

    def test_span_stays_on_original_sequence(self):
        from scripts.experiments.opd_evolution_research.xp import span,norm
        for s,phrase in [('前言。你已经\n掌握了。你已经掌握了。','已经掌握'),
                         ('a🪐b𝑥c','🪐b𝑥'),('一步，先做一步','一步')]:
            # Force one extra boundary relative to canonical tokenization.
            ids=sum((c.encode(v) for v in s),[])
            a,b,t=span(ids,s,phrase)
            self.assertEqual(t,c.decode(ids[a:b]))
            self.assertTrue(norm(c.decode(ids[:a])).endswith(norm(s).split(phrase)[0]))
            self.assertIn(phrase,norm(t))
        self.assertRaises(ValueError,span,c.encode('没有'),'没有','另一句')
    def test_sampled_logit_sign(self):
        from scripts.experiments.opd_evolution_research.xp import difference
        from math import log
        import torch
        student=torch.tensor([[.6,.4],[.15,.85],[.2,.8]],dtype=torch.double).log().requires_grad_()
        teacher=torch.tensor([[.5,.5],[.45,.55],[.25,.75]],dtype=torch.double)
        logs={'lesson':teacher[:,0].log().tolist(),'neutral':[log(.8)]*3}
        loss=torch.nn.functional.kl_div(student.log_softmax(-1),teacher,reduction='batchmean')*.125
        loss.backward()
        z=difference(logs,1,3,'lesson','neutral',student.detach()[:,0].tolist())
        self.assertEqual(z['down'],2)
        self.assertEqual(z['lesson_up'],2)
        self.assertLess(z['mean_lp'],0)
        self.assertGreater(z['lesson_scaled'],0)
        self.assertAlmostEqual(z['lesson_scaled'],-student.grad[1:,0].sum().item(),places=12)
        self.assertRaises(AssertionError,difference,logs,1,1,'lesson','neutral')
    def test_relation_cutoff_and_fallback(self):
        from scripts.experiments.opd_evolution_research.release_join import local,parse_visible
        def ev(i,t,ok):return dict(i=i,first=True,t=t,correct=ok,q='100')
        e=ev(1,'2023-01-01T00:00:00.002000',1)
        a='当前题\n[101]\n题面\n时间: 2023-01-01T06:12:00\n结果: 错误\n学情记录\n'
        b={'可引用历史':['[100]\n内容\n时间: 2023-01-01T00:00:00.002000\n结果: 正确']}
        body=a+json.dumps(b,ensure_ascii=False)+'\n预测诊断：test'
        self.assertEqual(parse_visible(body,[e]),('101','2023-01-01T06:12:00',{1}))
        for bad in (body.replace('正确','错误'),body.replace('.002000',''),body.replace('[100]','[102]')):
            self.assertRaises(AssertionError,parse_visible,bad,[e])
        self.assertEqual(local([],.75)['route'],'A')
        self.assertEqual(local([],.74)['route'],'B')
        records=[ev(i,str(i),1) for i in range(6)]+[ev(6,'5',0)]
        m=local(records,.5)
        self.assertEqual(m['n'],5)
        self.assertEqual(m['events'],list(range(1,7)))
        self.assertAlmostEqual(m['score'],(1+4+.5)/7,places=12)
        self.assertRaises(AssertionError,local,[e|{'first':False}],.75)
    def test_attribution_exposure(self):
        from scripts.experiments.opd_evolution_research.attribution import enrich,contrast,interaction,strat
        keys=dict(idx=0,id='u',q='42')
        inp=dict(keys,cards=[[],[dict(q='99'),dict(q='21')]])
        raw=dict(keys,variant='a@H',cards=1,cluster=1,old_overlap=False,prediction='p',history=1,
                 image=False,contents='[99]和[21]你已经掌握。',quote='已经掌握',unsupported=1,
                 mastery=True,ids=['21','99','21'],input_hash='xx',n_chars=15,size=7,empty=False,
                 tag='C',finished=1,actual_joint=0,error=0,uncertain=0,answer=0,ended=True)
        v=enrich(raw,inp)
        w=enrich(dict(raw,contents='[99][21]需要再想一想。',quote='',ids=['99','21'],mastery=False,
                   unsupported=0,variant='b@H',tag='U',uncertain=1,finished=0),inp)
        z=contrast(v,w)
        self.assertEqual(z['same_refs'],1)
        self.assertEqual(z['delta']['worst'],0)
        self.assertEqual(z['delta']['best'],1)
        self.assertEqual(strat([z])['same_refs']['fact']['increase']['unsupported'],1)
        self.assertEqual(contrast(w,v)['delta']['best'],0)
        self.assertEqual(interaction([z],[contrast(w,v)])[0]['delta']['best'],2)
        self.assertRaises(AssertionError,contrast,v,w|{'input_hash':'bad'})
        self.assertRaises(AssertionError,enrich,raw|{'ids':['43']},inp)
        self.assertRaises(AssertionError,enrich,raw|{'quote':'不存在'} ,inp)
        self.assertRaises(AssertionError,enrich,raw|{'image':True},inp)
    def test_averaging_is_not_doubling(self):
        from scripts.experiments.opd_evolution_research.attribution import seedpair,FACT,MATH
        def data(s):
            return [dict(idx=i,q=q,cluster=int(q),image=False,old_overlap=False,delta={k:s*v for k in FACT+MATH+('worst','best')})
                    for i,(q,v) in enumerate([('1',1),('1',1),('2',-1)])]
        vv,c=seedpair([data(1),data(-1)])
        self.assertEqual(c['text']['questions'],2)
        self.assertEqual(c['text']['rows'],3)
        self.assertEqual(c['text']['patterns']['joint'],{'+-':2,'-+':1})
        self.assertEqual(c['text']['ci95']['finished'],[0.,0.])
        self.assertEqual(seedpair([data(1)])[1]['text']['mean']['finished'],0.)
        self.assertRaises(AssertionError,seedpair,[data(1),list(reversed(data(1)))])
    def test_one_factor_only(self):
        import unittest.mock
        from scripts.experiments.opd_evolution_research import study,common as c
        from scripts.experiments.opd_evolution_research.materials import control,swap
        table=control('mat_pre01','demos01','freeze02','choice01')
        z=c.rows(c.use('demos01','tasks.jsonl'))
        prompts=c.rows(c.use('first_long01','tasks.jsonl'))
        for x,y in zip(table,z,strict=True):
            self.assertEqual(set(k for k in x if x[k]!=y[k]),{'teacher'})
            self.assertEqual(len(x['teacher']['ids']),len(y['teacher']['ids']))
        self.assertRaises(AssertionError,swap,z[0],prompts[1])
        self.assertRaises(AssertionError,swap,table[0],prompts[0])
        for seed in ('42','314'):
            with unittest.mock.patch.object(study,'package') as paused:
                study.run(c.ROOT/'mat_pre01','freeze02','choice01','material','short',seed,'none','mat_pre01')
                paused.assert_called_once()
                data,work=paused.call_args.args[1:3]
                self.assertEqual(work['arms'],['fixed','live'])
                self.assertEqual(len(data),8)
                self.assertEqual(work['planned_updates'],4)
                ref=c.read(c.ROOT/('fit'+seed+'01')/'payload/bind.json')
                self.assertEqual(work['order'][seed],ref['order'][seed][:2])
                self.assertEqual(work['parents'],ref['parents'])
                self.assertTrue(all(y['teachers']['fixed']==y['teachers']['live']==x['teacher']
                                     for y in data for x in table if y['idx']==x['idx']))
                self.assertRaises(AssertionError,study.run,c.ROOT/'mat_pre01','freeze02','choice01','material',
                    'formal',seed,'short_ok01','mat_pre01')
                self.assertEqual(paused.call_count,1)
    def test_only_observed_unambiguous_pair(self):
        from scripts.experiments.opd_evolution_research.support import opposite,combine
        from scripts.experiments.opd_evolution_research.training_support import polarity
        a=dict(idx=5,diag='d',strategy='b',q='1',action='A',image=False,codes={'20':[1],'21':[0,1]},
            op=['20'],stem='题',J_hash='old',n=2,hit=1,coded=True)
        b=dict(a,idx=6,codes={'20':[0],'21':[0]},J_hash='different')
        self.assertEqual(opposite(a['codes'],b['codes']),['20'])
        self.assertTrue(combine(a,b)['comparable'])
        self.assertFalse(combine(a,dict(b,action='B'))['comparable'])
        self.assertFalse(combine(a,dict(b,diag='x'))['comparable'])
        self.assertEqual(combine(a,dict(b,op=[]))['opposed_same_operation'],[])
        self.assertEqual(polarity(a['codes']),'mixed')
        self.assertEqual(polarity(b['codes']),'all_wrong')
        self.assertEqual(polarity({}),'none')
    def test_between_seed_contrast(self):
        from scripts.experiments.opd_evolution_research.across import contrast
        import numpy as np
        a,b,c,d=(np.array(r,dtype=float) for r in ((1,2,0),(1,0,1),(3,-6,7),(2,1,8)))
        sq=lambda p,q:np.square(p-q).sum()
        r=contrast(a,b,c,d,sq)
        self.assertAlmostEqual(r['cos'],np.dot(a-b,c-d)/(np.linalg.norm(a-b)*np.linalg.norm(c-d)))
        self.assertAlmostEqual(r['distance'],np.linalg.norm((a-b)-(c-d)))
        self.assertAlmostEqual(contrast(c,d,d,c,sq)['cos'],-1)
        self.assertRaises(AssertionError,contrast,a,a,b,c,sq)
    def test_train_handoff_boundaries(self):
        from scripts.experiments.opd_evolution_research.handoff_replay import load_source,equations
        from scripts.experiments.opd_evolution_research import common as c
        a,b,ref,audit,e,manifest=load_source()
        recv=c.rows(c.use('received01','tasks.jsonl'))
        key=c.rows(c.use('received01','samples.jsonl'))
        self.assertTrue(manifest['train_only'])
        self.assertEqual(sum(bool(z['card_prompt']['cards']) for z in e),16)
        self.assertEqual(len(audit),18)
        for u,t,w,(correct,foil,x),reply,ans in zip(a,b,ref,equations(),recv,key,strict=True):
            self.assertEqual(set(reply),{'idx','messages','prompt','options','tails','targets'})
            self.assertEqual((ans['id'],ans['substitute']),(u['id'],x))
            self.assertNotIn(u['id'],str(reply))
            self.assertNotIn(w['clue'],str(reply['messages']))
            self.assertEqual(reply['prompt'],c.prompt(u['messages']))
            self.assertEqual([c.decode(reply['targets'][n][:-1]) for n in [ans['answer'],1-ans['answer']]],[correct,foil])
            self.assertEqual([k[-1] for k in reply['targets']],[151645,151645])
            self.assertEqual(len(reply['tails'][1]),len(reply['tails'][2]))
            self.assertEqual(len(t['trajectory']),5)
            for condition,suffix in zip(('plain','neutral','privileged'),reply['tails'],strict=True):
                start=len(reply['prompt'])+len(t['trajectory'])+len(suffix)-1
                v=audit[u['id'],condition]
                self.assertEqual((start,start+len(w['correct_ids'])),(v['start'],v['stop_exclusive']))
    def test_cue_position_exact_multiset(self):
        from scripts.experiments.opd_evolution_research import common as c,cue
        import copy
        from collections import Counter
        cases=c.rows(c.use('focus01','tasks.jsonl'))
        probes=c.rows(c.use('cue01','tasks.jsonl'))
        for i,x in enumerate(cases):
            y=cue.variants(x)
            self.assertEqual(y,probes[2*i:2*i+2])
            k=next(iter(x['cuts']));d=x['cuts'][k]
            aa=y[0]['prompts']['M']['ids']+y[0]['cuts'][k]
            bb=y[1]['prompts']['N']['ids']+y[1]['cuts'][k]
            self.assertNotEqual(aa,bb)
            self.assertEqual(Counter(aa),Counter(bb))
            self.assertEqual(y[0]['cuts'][k][:len(d)+1],d+[151645])
            self.assertEqual(y[1]['cuts'][k][:len(d)+1],d+[151645])
            self.assertEqual(y[0]['answers'],x['answers'])
        bad=copy.deepcopy(cases[0]);bad['prompts']['M']['ids'][-1]+=1
        self.assertRaises(AssertionError,cue.variants,bad)
        bad=copy.deepcopy(cases[0]);bad['prompts']['N']=bad['prompts']['M']
        self.assertRaises(AssertionError,cue.variants,bad)
    def test_no_retry_limit_and_preselection(self):
        from scripts.experiments.opd_evolution_research import budget as b
        from collections import Counter
        jobs=c.rows(c.use('budget02','jobs.jsonl'))
        cases=c.rows(c.use('budget02','samples.jsonl'))
        inputs=[r for r in c.rows(c.use('read02','samples.jsonl')) if r['model']=='live_42' and r['field']=='J']
        self.assertEqual(168,len(cases))
        self.assertEqual(len(jobs),157)
        self.assertEqual(len({r['request'] for r in jobs}),len(jobs))
        self.assertEqual({x['request'] for x in cases},{x['request'] for x in jobs})
        self.assertEqual(Counter(x['model'] for x in cases),{k:28 for k in b.MODELS})
        self.assertEqual({t['index'] for t in cases},set(b.choose(inputs)))
        self.assertEqual(b.choose(inputs),b.choose([dict(t,contents='',prediction='',size=0) for t in reversed(inputs)]))
        self.assertEqual(Counter(x['stratum'] for x in b.choose(inputs).values()),b.TAKE)
        self.assertRaises(AssertionError,b.choose,inputs[1:]+inputs[1:2])
    def test_content_missing_does_not_pay_or_impute(self):
        from scripts.experiments.opd_evolution_research.budget_read import compare,collapse,b
        def obs(i,r,s):
            return dict(index=i,q=str(i),id=str(i),cluster=str(i),stratum='text_unseen',
                    input_hash='h',request=r,scores=None if s is None else dict.fromkeys(b.KEYS,s))
        left=[obs(0,'a',4),obs(1,'c',None),obs(2,'s',None),obs(3,'e',3)]
        right=[obs(0,'b',3),obs(1,'d',4),obs(2,'s',None),obs(3,'e',3)]
        v,t=compare(list(zip(left,right)))
        self.assertEqual((v['total'],v['n'],v['gain'],v['tie'],v['failed']),(4,2,1,1,2))
        self.assertEqual(v['range_full'],[-.5,.5])
        self.assertEqual(collapse(left)['scored'],2)
        self.assertEqual(collapse(left)['average']['overall_score'],3.5)
        self.assertRaises(AssertionError,compare,[(left[2],dict(right[2],scores=right[0]['scores']))])
        self.assertRaises(AssertionError,compare,[(left[0],dict(right[0],input_hash='other'))])
        self.assertEqual(compare([(left[2],right[2])])[0]['range_full'],[0,0])
    def test_prior_numeric_screen(self):
        from scripts.experiments.opd_evolution_research.retell import extract
        a,b,d='2026-01-01 12:00:00','2026-01-09 13:00:00','2026-01-10 12:00:00'
        st=[dict(q='22',time=a)]
        hist=[dict(q='22',t=g) for g in [a,b,d]]
        def r(x):return extract(x,'15',st,hist,d)
        self.assertIsNone(r('刚才你在[15]做得好，3加4是多少？'))
        self.assertIsNone(r('刚才你在[22]和[22]都答对了'))
        self.assertIsNone(r('先看[21]求5'))
        self.assertIsNone(r('这次先看[22]求5'))
        self.assertFalse(r('刚才[22]答对了，现在看数字3')['numeric'])
        x=r('你刚才在【22】答对了，当时总数是30个。现在求60。')
        self.assertTrue(x['numeric'] and x['week'] and x['day'])
        self.assertFalse(x['day_all'])
        self.assertEqual(x['latest'],b)
        self.assertNotIn('60',x['excerpt'])
        self.assertRaises(AssertionError,extract,'[22]总数是6','15',[dict(q='22',time=d)],hist,d)
    def test_replayed_train_numerical_path(self):
        from scripts.experiments.opd_evolution_research import reconstruct as v
        files,tasks=v.cases()
        self.assertEqual(set(files),{'legacy_plan.py','old.tgz'})
        self.assertEqual(len(tasks),6)
        for r in tasks:
            self.assertEqual(r['batch'][r['row']],dict(ids=r['prompt'],options=r['options']))
            self.assertEqual(len(r['frozen']),5)
            self.assertTrue(all(j in w for j,w in zip(r['frozen'],r['options'],strict=True)))
            self.assertEqual(len(r['targets'][0]),len(r['targets'][1]))
    def test_hold_binder_constant(self):
        from scripts.experiments.opd_evolution_research.focus_bridge import separate
        card=dict(prior=0,fact='题甲答错。',relation='同求除数。')
        base=dict(action='HOKRF',status='ready',route='verified_form',gate='accepted',
               reference=True,relation=True,screen='keep',body='本题甲',shown='题甲答错。同求除数。本题甲')
        new=dict(base,body='本题乙',shown='题甲答错。同求除数。本题乙')
        t=separate(base,new,'HOKRF',card)
        self.assertTrue(t['changed'])
        self.assertFalse(t['first_component_changed'])
        self.assertRaises(AssertionError,separate,base,dict(new,shown='本题乙'),'HOKRF',card)
        self.assertRaises(AssertionError,separate,base,new,'HOKRF',dict(card,prior=1))
        self.assertRaises(AssertionError,separate,base,dict(new,gate='conflict'),'HOKRF',card)
        self.assertRaises(AssertionError,separate,dict(base,action='HLKRF'),dict(new,action='HLKRF'),'HLKRF',card)
    def test_step_position(self):
        from scripts.experiments.opd_evolution_research.before_step import split_tokens,build
        for old,anchor in [('甲乙在做作业。','乙'),('学生','生'),('学生','学'),('AⓂ️#三先变，','三先')]:
            z=c.encode(old);left,back=split_tokens(z,anchor)
            self.assertEqual(left,z[:len(left)])
            self.assertEqual(c.decode(left)+back,old.split(anchor)[0])
            self.assertNotIn('\ufffd',c.decode(left))
        for old,mark in [('重复重复','重复'),('开头','末尾')]:
            self.assertRaises(AssertionError,split_tokens,c.encode(old),mark)
        pairs,meta,_=build('focus01',c.DATA/'before_step.psv')
        key={x['idx']:x for x in meta}
        self.assertEqual((len(pairs),len(key),sum(not t['offset'] for t in meta)),(28,28,3))
        for v in pairs:
            t=key[v['idx']];y,n=v['positive'],1-v['positive']
            self.assertEqual([c.decode(v['answers'][j]) for j in (y,n)],[t['yes'],t['no']])
            self.assertEqual(len(v['answers'][y]),len(v['answers'][n]))
            self.assertEqual(c.decode(v['cuts']['at'])+t['back'],t['original'].split(t['anchor'])[0])
        self.assertEqual(6741%1000,741)
        self.assertEqual(741%8,141%8)
        self.assertEqual((75-(90-55),15*5-10,12*5+5),(40,65,65))
        self.assertEqual((2014//2-2,32//(3+1),24-(24-6)//2),(1005,8,15))
        self.assertEqual(3+2<6,True)
        self.assertEqual((198,164,102).count(100),0)
    def test_opening_not_content(self):
        from scripts.experiments.opd_evolution_research.opening_cross import flags,pick
        v=dict(contents='你卡在哪里？ ',ended=True,one_q=True,history=0,unsupported=0,
             size=6,empty=False,image=False,bracket=False,tag='O',actual_joint=0,finished=0,error=0,uncertain=0,answer=0)
        self.assertEqual((flags(v)['stop_question'],flags(v)['joint_question']),(1,0))
        good=dict(v,tag='C',finished=1,actual_joint=1,contents='两块一份，三份有多少？')
        self.assertEqual(flags(good)['joint_question'],1)
        self.assertEqual(flags(dict(good,unsupported=1,actual_joint=0))['joint_question'],0)
        for s in ['真的吗？？','先分几份？再说说','。','']:
            self.assertEqual(flags(dict(good,contents=s))['stop_question'],0)
        self.assertNotIn('joint_question',flags(dict(good,image=True)))
        self.assertEqual(flags(dict(good,ended=False))['stop_question'],0)
        def row(a,b,c):
            return dict(methods={'A':dict(metric=a),'B':dict(metric=b),'J':dict(metric=a if c=='A' else b)},choices={'J':c})
        items=[row(1,1,'A'),row(0,0,'A'),row(1,0,'A'),row(0,1,'A')]
        self.assertEqual(set(pick(items,'metric','J').values()),{1})
        items[2]['choices']['J']='B'
        self.assertRaises(AssertionError,pick,items,'metric','J')
    def test_observed_prefix_and_loss(self):
        from scripts.experiments.opd_evolution_research.exposure import covered
        from scripts.experiments.opd_evolution_research.observed_effect import projected
        from scripts.experiments.opd_evolution_research.observed import score,mismatch
        self.assertEqual(covered([8,9,7,1],1,[9,8,1]),[True,True,False])
        self.assertEqual(covered([8,9,7],1,[9,7,1]),[True,True,False])
        self.assertEqual(covered([8],1,[9]),[False])
        self.assertRaises(AssertionError,covered,[8],2,[9])
        a,b=projected(.12,[.60,.04],.01),projected(.12,[.45,.01],.01)
        self.assertGreater(b['ratio'],a['ratio'])
        self.assertLess(b['relative'],a['relative'])
        self.assertLess(b['wrong'],0)
        self.assertRaises(AssertionError,projected,.13,[.8,.9],.01)
        t=[[-2.,-4.],[-3.,-2.]]
        self.assertEqual(score(t,1)['margin'],1.)
        self.assertEqual(score(t,0)['right'],0)
        self.assertAlmostEqual(score(t,1)['prob']+score(t,0)['prob'],1.)
        self.assertRaises(ValueError,mismatch,t,[t[0]])
    def test_exact_opening_shuffle(self):
        from scripts.experiments.opd_evolution_research.selection_mix import summary,counts,parts
        from itertools import combinations
        from collections import Counter
        for d in ([1,0,-1],[1,1,1],[-1,-1,1,1,0,0,0,0]):
            for k in range(len(d)+1):self.assertEqual(counts(d,k),Counter(map(sum,combinations(d,k))))
        def t(i,a,b,g):
            return dict(idx=i,q=i//2,prediction=i,choices={'J':g},methods={k:{'u':v} for k,v in [('A',a),('B',b),('J',a if g=='A' else b)]})
        d=[t(0,1,0,'A'),t(1,0,1,'B'),t(2,0,1,'A'),t(3,1,1,'A')]
        v,_=summary(d,['q'],'u','J')
        self.assertEqual([v[k] for k in ('actual','expected','difference','mixed','varies','cells')],[3,2,1,1,1,2])
        self.assertEqual(v['histogram'],{1:1,3:1})
        w,_=summary(d,['q','prediction'],'u','J')
        self.assertEqual(w['difference'],0.)
        r=parts({'J':v,'T':w},'T')
        self.assertEqual([r[k] for k in ('raw','allocation','proportion','other_allocation')],[0,1,-1,0])
        d[0]['choices']['J']='B'
        self.assertRaises(AssertionError,summary,d,['q'],'u','J')
    def test_stored_public_steps(self):
        from scripts.experiments.opd_evolution_research import common as c
        from scripts.experiments.opd_evolution_research.step_read import measure,compare
        tasks=c.rows(c.use('step_bank03','tasks.jsonl'));refs=c.read(c.use('step_bank03','references.json'))
        meta={z['id']:z for z in c.rows(c.use('step_bank03','samples.jsonl'))}
        self.assertEqual((len(tasks),len(refs),len(meta)),(124,124,124))
        self.assertEqual(sum(v['wave']=='prior' for v in meta.values()),28)
        self.assertEqual(sum(v['wave']=='old' and v['group']=='screen' for v in meta.values()),31)
        for x in tasks:
            self.assertEqual(set(x),{'id','idx','q','prompt','prefix','answers'})
            r=refs[x['id']];s=meta[x['id']]
            v=measure(x,r,s['positive'])
            u=measure(x,r,1-s['positive'])
            self.assertAlmostEqual(v['margin'],s['public'])
            self.assertAlmostEqual(v['prob']+u['prob'],1.)
            self.assertEqual(v['right'],u['wrong'])
        self.assertRaises(AssertionError,measure,x,dict(r,offset=r['offset']+1),0)
        g=dict(v,id=23,q='0',cluster='007',teacher=1.)
        sample={'origin':g,'fixed_42':dict(g,margin=g['margin']+4.),'fixed_314':dict(g,margin=g['margin']-2.)}
        report=compare([sample],'fixed','origin')
        self.assertAlmostEqual(report['stats']['mean']['margin'],1.)
        self.assertEqual(report['stats']['questions'],1)
        self.assertEqual(report['same_sign'],1)
    def test_praise_is_not_process_label(self):
        from scripts.experiments.opd_evolution_research.encouragement import trace
        note='小同学，刚才你在[77]题里表现得很棒！这次能算出几倍吗？'
        ev=[dict(correct=0,q='77',time='2020-12-01')]
        a=trace(note,'12',ev)
        self.assertEqual([a['outcome'],a['hit']],['error',1])
        self.assertEqual(trace(note,'12',ev+[dict(ev[0],correct=1)])['outcome'],'mixed')
        self.assertEqual(trace(note.replace('刚才','但是'),'12',ev)['hit'],0)
        self.assertEqual(trace(note.replace('表现得很棒','想了什么'),'12',ev)['hit'],0)
        self.assertIsNone(trace(note,'77',ev))
        self.assertIsNone(trace(note,'12',[]))
        self.assertIsNone(trace(note.replace('刚才','[56]刚才'),'12',ev))
    def test_budget_coverage_and_shared_marks(self):
        from fractions import Fraction
        from scripts.experiments.opd_evolution_research.content_scope import allocation
        from scripts.experiments.opd_evolution_research.rating_stability import bound,audit
        z=allocation([(3,1,1),(2,1,1)])
        self.assertAlmostEqual(z['expected'],1/3+1/2)
        self.assertAlmostEqual(z['counts'][2],1/6)
        self.assertEqual(allocation([(3,0,1),(5,5,2)])['counts'],{2:1})
        f=bound(Fraction(2,3),{'x':-Fraction(1,6),'y':Fraction(2,3),'z':-Fraction(1,2)})
        self.assertEqual(f['n'],2)
        self.assertAlmostEqual(f['rank'][1]['result'],0.)
        def row(i,name,label):
            return dict(idx=i,q=str(i),cluster=str(i),contents=name,unsupported=label,tag=None,image=True)
        batch=[(1,row(0,'same',0)),(-1,row(0,'bad',1)),(1,row(1,'same',0)),(-1,row(1,'same',0))]*2
        v=audit(batch,'unsupported')
        self.assertAlmostEqual(v['difference'],-.5)
        self.assertEqual(v['labels']['claims']['n'],1)
        self.assertEqual(v['min_excluding_cluster'],-1)
        self.assertEqual(v['max_excluding_cluster'],0)
        self.assertRaises(AssertionError,audit,batch+[(1,row(0,'same',1))],'unsupported')
    def test_error_stability(self):
        from scripts.experiments.opd_evolution_research.rating_stability import audit
        from scripts.experiments.opd_evolution_research.transfer_steps import describe
        def row(i,t):
            return dict(idx=i,q=str(i),cluster=str(i),contents=t,unsupported=1,tag=t,image=False,error=int(t in ('BL','E')))
        data=[(1,row(0,'BL')),(-1,row(0,'U')),(1,row(1,'E')),(-1,row(1,'C'))]*2
        v=audit(data,'error')
        self.assertEqual((v['difference'],v['labels']['math']['n']),(1.,2))
        self.assertEqual(set(v['labels']),{'math'})
        a=dict(id=40,margin=-.3,first=.2,tie=False,prob=.425)
        b=dict(a,margin=.1,prob=.525)
        z=describe(dict(live_42=b,nlive_42=a),'live','42')
        self.assertEqual(z['switch'],'wr')
        self.assertAlmostEqual(z['prob'],.1)
        self.assertRaises(AssertionError,describe,dict(live_42=dict(b,id=50),nlive_42=a),'live','42')
    def test_matching_materials_and_flow(self):
        from scripts.experiments.opd_evolution_research.material_flow import pair,aggregate
        m=dict(idx=0,q='3',id='student',cluster='q',old_overlap=False,prediction='D',
               input_hash='shared',image=False,field='H',model='live_42',contents='甲',variant='live_42@H',
               why='wrong',tag='B',history=1,n_chars=1,size=2,unsupported=0,answer=0,error=1,finished=0,actual_joint=0)
        n=dict(m,contents='乙',tag='C',why='',finished=1,error=0,actual_joint=1,variant='nlive_42@H')
        other=dict(n,tag='U',finished=0,actual_joint=0)
        self.assertEqual(pair(m,n)['sample'],1)
        changes=aggregate([pair(m,n),pair(other,m),pair(m,other)])
        self.assertEqual((changes['repair'],changes['harm'],changes['gains'],changes['loss']),(1,2,0,1))
        self.assertEqual(changes['flows']['pass>error'],1)
        for k in ('idx','input_hash','prediction','id','old_overlap','field'):
            self.assertRaises(AssertionError,pair,m,dict(n,**{k:'mismatch'}))
        self.assertRaises(AssertionError,pair,m,dict(n,tag='E'))
if __name__=='__main__':unittest.main()
