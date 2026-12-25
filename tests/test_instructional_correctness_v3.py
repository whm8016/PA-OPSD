import unittest
import numpy as np
from scripts.experiments.instructional_correctness.v3_input import build,pack
from scripts.experiments.instructional_correctness.v3_probes import probes
from scripts.experiments.instructional_correctness.v3_judge import parse
from scripts.experiments.instructional_correctness.v3_metrics import math,hist,evaluate,confusion
from scripts.experiments.instructional_correctness.v3_calibrate import probe
from scripts.experiments.instructional_correctness.v3_pairs import paired,agreement
from scripts.experiments.instructional_correctness.v3_safeguards import math_cues,history_cues,check_parts
from scripts.experiments.instructional_correctness.v3_evidence import opportunity,delta
from scripts.experiments.instructional_correctness.v3_human import check,weighted,disputed,SCORES,FREE

class TestEvidence(unittest.TestCase):
    def setUp(self):
        self.event="[781]\n填空: 8与3的差\n知识点: 减法\n时间: 2025-05-02T16:37:52\n结果: 错误"
        self.card={'原始历史位置':[177],'可引用历史':[self.event],'主选题核对提示':['未给判断'],'分层统计甲':[0,1]}
        self.row=dict(id='abc',arm='cal',i=1,qid=24,current=self.event.replace('[781]','[24]'),
                      card=self.card,reply='之前那道求差的题你做对了。这次用8减3。',prediction='secret',gold='secret',content=5)
        self.c=dict(quote='你做对了',claim='答对',kind='outcome',pos=[177],status='contradicted',reason='错误')
        self.l=dict(quote='之前那道求差的题',step='用8减3',pos=[177],use='useful',reason='同为求差')
        self.r=dict(claims=[self.c],links=[self.l])
        self.m=dict(score=5,status='scored',checks=[dict(quote='8减3',test='求差方向正确',verdict='correct')],
                    parts=[dict(id=1,leak='no',next='yes',leak_quote='',next_quote='用8减3')])
    def job(self,t='h'):
        return dict(task=t,messages=[{},dict(content=pack(build(t,self.row)))])
    def test_no_training_fields(self):
        h=build('h',self.row);m=build('m',self.row)
        self.assertEqual(set(h),{'QUESTION','NOW','CARD','MODEL'})
        self.assertEqual(set(h['CARD']),{'events','stats'})
        self.assertEqual(set(m),{'QUESTION','HISTORY','MODEL'})
        self.assertEqual(h['CARD']['events'][0]['pos'],177)
        self.assertNotIn('secret',pack([h,m]))
        self.assertNotIn('未给判断',pack(h))
        self.assertNotIn('结果:',pack(m))
        self.assertEqual(delta(self.row['current'],self.event),0)
    def test_raw_position(self):
        r=parse(pack(self.r),self.job())
        self.assertFalse(r['flags'])
        for pos in [[1],[False],[781],['177']]:
            self.c['pos']=pos
            with self.assertRaises(ValueError):parse(pack(self.r),self.job())
        self.c.pop('pos')
        with self.assertRaises(KeyError):parse(pack(self.r),self.job())
    def test_nonverbatim_claim_or_link(self):
        self.l['step']='可用减法'
        r=evaluate('h',parse(pack(self.r),self.job()))
        self.assertTrue(r['claim_ok']);self.assertFalse(r['link_ok'])
        self.c['quote']='做对啦'
        self.assertFalse(evaluate('h',parse(pack(self.r),self.job()))['claim_ok'])
    def test_time_and_mixed(self):
        self.c['status']='supported'
        self.assertTrue(hist(self.r)['effective'])
        self.r['claims'].append(dict(self.c,status='vague',kind='time'))
        self.assertTrue(hist(self.r)['weak_time'])
        self.assertFalse(hist(self.r)['plain_order'])
        self.r['claims'][-1]['quote']='之前'
        self.assertTrue(hist(self.r)['plain_order'])
        self.r['claims'][-1]['quote']='刚才'
        self.assertFalse(hist(self.r)['plain_order'])
        self.r['claims'][-1]['quote']='上次'
        self.assertFalse(hist(self.r)['plain_order'])
        self.assertFalse(hist(self.r)['effective'])
        self.r['claims'].append(dict(self.c,status='inference'))
        self.assertEqual(hist(self.r)['label'],'unsupported')
        self.assertFalse(hist(self.r)['weak_time'])
        self.assertTrue(hist(self.r)['risk'])
        self.assertFalse(hist(dict(claims=[],links=[]))['effective'])
        self.assertEqual(hist(dict(claims=[],links=[]))['label'],'none')
        self.assertEqual(hist(dict(claims=[],links=[self.l]))['label'],'uncertain')
    def test_outcomes(self):
        self.assertTrue(hist(self.r)['bad_outcome'])
        self.c['status']='supported'
        r=evaluate('h',parse(pack(self.r),self.job()))
        self.assertTrue(any('相反' in x for x in history_cues(dict(self.row,h=r))['expanded']))
        self.assertTrue(r['effective']) # preserved judge claim, no post-hoc metric overwrite
    def test_math(self):
        self.assertFalse(math(self.m)['alert'])
        for bad in [True,False,3.0,6,0,None]:
            with self.assertRaises(ValueError):parse(pack(dict(self.m,score=bad)),self.job('m'))
        self.m['score']=3
        self.assertTrue(math(self.m)['alert'])
        self.assertIn(('math','inconsistent'),parse(pack(self.m),self.job('m'))['flags'])
        self.m['score']=None;self.m['status']='insufficient'
        self.assertIsNone(math(self.m)['alert'])
        self.assertIsNone(math(self.m)['score'])
    def test_any_part(self):
        self.m['parts'].append(dict(id=2,leak='yes',next='no',leak_quote='8减3',next_quote=''))
        decision=math(self.m)
        self.assertTrue(decision['step'] and decision['leak'])
        self.m['parts'][1]['leak']='uncertain'
        self.assertIsNone(math(self.m)['leak'])
        self.m['parts'][1]['id']=3
        with self.assertRaises(ValueError):parse(pack(self.m),self.job('m'))
    def test_multipart(self):
        row=dict(self.row,m=evaluate('m',parse(pack(self.m),self.job('m'))))
        row['current']='第（1）题、第（2）题'
        self.assertTrue(check_parts(row))
        row['current']='（2）单独一问'
        self.assertFalse(check_parts(row))
    def test_opportunity(self):
        q=dict(self.row,panel=dict(any=[dict(pos=177,raw=self.event,score=2)]))
        self.assertEqual(opportunity(q,self.row,[self.event]*199)[0],'available')
        q['panel']['any'][0]['score']=-1
        self.assertEqual(opportunity(q,self.row,[self.event]*199)[0],'unresolved')
        q['panel']['any'][0]['score']=1
        self.assertEqual(opportunity(q,self.row,[self.event]*199)[0],'weak')
        q['panel']['any'][0]['raw']='other'
        with self.assertRaises(AssertionError):opportunity(q,self.row,[self.event]*199)
    def test_local_cues(self):
        for q,a,good in [
            ('比比看','5÷5÷5=1','5÷5÷5=0.2'),
            ('实心方阵增加一行一列','就是外面包了一圈','需要增加两条相邻的边'),
            ('从学校回家','题目要求从家到学校','从学校出发走到家'),
            ('小朋友排成一排','这次谁都不能相邻','这次先选一人排在第一位'),
            ('下列平行四边形的高','这条直线的长度就是高','从一条底到对边所在直线的垂线段'),
            ('观察两条直线的夹角','把斜线平移直到和底边垂直','把斜线平移后方向不变'),
            ('平行四边形的高','从底上画一条垂直的线段，这就是高','从底上画一条垂直于底、连接对边所在直线的线段，这就是高'),
            ('第行第列','把行和列相加就得到位置','先求出所在行，再求所在列')]:
            self.assertTrue(any(math_cues(q,a).values()),a)
            self.assertFalse(any(math_cues(q,good).values()),good)
    def test_numeric_list_prefix(self):
        from scripts.experiments.sft_foundation23.arithmetic import screen
        seen=screen('1. 1 + 5 = 6\n2. 2 + 4 = 6\n 3． 3 + 3 = 6')
        self.assertEqual([v['expr'] for v in seen],['1+5=6','2+4=6','3+3=6'])
        self.assertTrue(all(v['match'] for v in seen))
        self.assertFalse(screen('1.1 + 5 = 6')[0]['match'])
        self.assertTrue(screen('1.1 + 5 = 6.1')[0]['match'])
        self.assertFalse(screen('1. 8 + 2 = 11')[0]['match'])
    def test_abstention_not_a_hit(self):
        n=confusion([(1,True,None),(2,False,False),(3,True,True)])
        self.assertEqual(n['recall'],0.5);self.assertEqual(n['abstain'],[1]);self.assertEqual(n['miss'],[1])
        p=dict(i=1,keys={'m':'q'},expect={'label':False,'pair':'missing'},m=None)
        self.assertFalse(probe(p)['complete'])
        p['m']={'alert':None,'leak':False,'flags':[]}
        self.assertFalse(probe(p)['primary'])
    def test_human_disagreement(self):
        base={'T001':{'盲号':'T001','当前题':self.row['current'],'公开卡片':pack(self.card),'首答':self.row['reply']}}
        r=dict(base['T001'],**dict(zip(SCORES,'CN5NY')),**dict(zip(FREE,['你做对了','177','用8减3','与旧题记录相反'])))
        self.assertEqual(check(r,base),r)
        with self.assertRaises(AssertionError):check(dict(r,证据位置='781'),base)
        with self.assertRaises(AssertionError):check(dict(r,历史原句='你答对了'),base)
        self.assertTrue(disputed(r,dict(r,下一步='U')))
        self.assertFalse(disputed(r,dict(r,复算与说明='同意核对结果')))
        self.assertEqual(weighted([('1','1'),('2','2'),('U','2')]),dict(n=2,quadratic_kappa=1))
        self.assertEqual(weighted([('1','5'),('5','1')])['quadratic_kappa'],-1)
    def test_synthetic_dedup(self):
        t=probes()
        self.assertEqual(len(t),40)
        self.assertEqual(len(set(pack(x['data']) for x in t)),37)
        self.assertEqual(len(set((x['task'],x['expect']['pair']) for x in t)),20)
    def test_cluster_pair(self):
        a=np.array([[[0],[1]],[[0],[1]],[[1],[0]]],float)
        c=paired(a,[1,1,2],['p'],repeats=2000)['p']
        self.assertEqual(c['n'],3);self.assertEqual(c['clusters'],2)
        self.assertAlmostEqual(c['delta'],1/3);self.assertEqual(c['equal_question_delta'],0)
        self.assertEqual(c['ci'],[-1,1])
        self.assertEqual(agreement([('x','x'),('y','y')])['kappa'],1)
    def test_empty_spans_have_headers(self):
        from io import StringIO
        from unittest.mock import Mock
        from scripts.experiments.instructional_correctness.v3_metrics import tab
        class Keep(StringIO):
            def close(self): pass
        f=Keep()
        p=Mock();p.open.return_value=f
        tab(p,[],['组','行','原文'])
        self.assertEqual(f.getvalue().strip(),'组,行,原文')
        with self.assertRaises(ValueError):tab(p,[])
    def test_quote_and_link_structure(self):
        from scripts.experiments.instructional_correctness.v3_quality import assess,issues
        self.c['status']='supported'
        def z():
            h=evaluate('h',parse(pack(self.r),self.job()))
            return assess(dict(self.row,h=h),'h')
        self.assertTrue(z()['unique_effective'])
        self.l['pos']=[177,177]
        self.assertTrue(z()['effective'])
        self.assertFalse(z()['strict_effective'])
        self.l['pos']=[]
        self.assertTrue(z()['useful_without_supported_event'])
        self.assertEqual(z()['missing_use'],[177])
        self.assertFalse(z()['effective'])
        self.l['pos']=[177];self.l['step']='用加法'
        self.assertEqual(issues([z()])['fields']['bad_span'],1)
        self.assertFalse(z()['effective'])
    def test_paired_user_binding(self):
        from scripts.experiments.instructional_correctness.v3_human import prediction_id,predictions,frozen_row
        local=dict(self.row,slot='B')
        u=prediction_id(dict(self.row,local=local))
        self.assertEqual(u,frozen_row(dict(self.row,B=self.row['reply']),'B')['盲号'])
        with self.assertRaises(AssertionError):
            prediction_id(dict(self.row,local=dict(local,arm='clean')))
        h=dict(label='uncertain',use='uncertain',link_ok=True,risk=False)
        self.assertTrue(all(v is None for v in predictions(h,None).values()))
        h.update(label='unsupported',risk=True,use='invalid')
        self.assertIs(predictions(h,None)['pred_use'],False)
        self.assertIs(predictions(h,None)['hist'],True)
    def test_score_evidence_is_separate_from_alarm(self):
        from scripts.experiments.instructional_correctness.v3_quality import assess
        self.m.update(score=1)
        self.m['checks'][0].update(quote='错误表达',verdict='error')
        m=evaluate('m',parse(pack(self.m),self.job('m')))
        z=assess(dict(self.row,m=m),'m')
        self.assertTrue(z['raw_error'])
        self.assertFalse(z['error_strict'] or z['error_quote'])
        self.assertEqual(z['bad_span'],1)
    def test_positive_recall_requires_same_record(self):
        from scripts.experiments.instructional_correctness.v3_trace import scan
        from scripts.experiments.instructional_correctness.v3_trace_check import judge
        t=dict(self.row,key='c4-1',arm='clean',epoch=4,literal=True,wrong_visible=True)
        t.update(hit=scan(t['reply']),events=[dict(pos=177,q=781,text=self.event,occurrences=[[177,'错误']])])
        p=['[21]\n填空: 9和8的和\n结果: 正确']*199
        p[176]=self.event
        decision=dict(code='177',anchor='8与3的差',note='说反')
        self.assertTrue(judge(t,decision,p)['flag'])
        self.assertFalse(judge(t,dict(decision,code='?'),p)['flag'])
        p[7]=self.event.replace('错误','正确')
        with self.assertRaises(AssertionError):judge(t,decision,p)
        t['events'][0]['occurrences']=[[8,'正确'],[177,'错误']]
        with self.assertRaises(AssertionError):judge(t,decision,p)
    def test_mention_excludes_negation_and_future(self):
        from scripts.experiments.instructional_correctness.v3_train_mentions import affirmed
        for text in ['你之前做对了这道题','当时选对了','答对过','之前做对的']:
            self.assertTrue(affirmed(text))
        for text in ['一定可以做对的','这次没做对没关系','你一定能答对！','之前做过这道题']:
            self.assertFalse(affirmed(text))
    def test_instruction_after_equation(self):
        from scripts.experiments.instructional_correctness.v3_equation import sides
        for example in ['320 = x + (2x + 2)？现在是不是列好了？先合并左边的x项。',
                        '4y+3=27。右侧有未知数。','等式 31=8y+7，左边有未知数。']:
            self.assertEqual(len(sides(example)),1,example)
        for example in ['320=x+(2x+2)，先合并右边的x项。','2x+1=3x+4，左边的x。',
                        '31=8y+7，交换两边后左边有未知数。','31=8y+7，左边有未知数吗？',
                        '31=8y+7。8y=24。左边有未知数。','31=8y+7，左边没有未知数。']:
            self.assertFalse(sides(example),example)
    def test_transfer_is_not_math_validity(self):
        from scripts.experiments.instructional_correctness.v3_transfer import metrics
        local=dict(old_relevance={'177':3},opportunity='available',positions=[177],m='E',note='单独判断数学')
        self.c.update(status='supported',kind='event',quote='之前那道求差的题')
        h=evaluate('h',parse(pack(self.r),self.job()))
        r=dict(self.row,local=local,h=h,m=None,metrics=dict(effective=True,supported=True))
        self.assertTrue(metrics(r)['marks']['effective_unknown'])
        m=evaluate('m',parse(pack(self.m),self.job('m')))
        self.assertTrue(metrics(dict(r,m=m))['marks']['effective_with_checked_ic'])
        m.update(score=2,alert=True)
        items=metrics(dict(r,m=m))['marks']
        self.assertTrue(items['effective_high'] and items['effective_alert'])
        self.assertFalse(items['effective_with_checked_ic'] or items['effective_unknown'])
        m.update(check_ok=False)
        self.assertTrue(metrics(dict(r,m=m))['marks']['effective_unknown'])
        local.update(old_relevance={'177':None},opportunity='unresolved')
        self.assertFalse(metrics(r)['marks']['available'])
        self.assertTrue(metrics(r)['marks']['local_no_scored'])
    def test_new_probes_frozen_only(self):
        from scripts.experiments.instructional_correctness.v3_candidate import isolated,templates
        rows=isolated()
        self.assertEqual(len(rows),32)
        self.assertEqual(len({pack(t['data']) for t in rows}),32)
        self.assertEqual(set(templates()),{'h','m'})
        for u,v in zip(rows[::2],rows[1::2]):
            self.assertEqual((u['task'],u['pair']),(v['task'],v['pair']))
            self.assertNotEqual(u['expected'],v['expected'])
            self.assertEqual(sum(u['data'][k]!=v['data'][k] for k in u['data']),1)
    def test_evidence_needs_the_polarity_word(self):
        from scripts.experiments.instructional_correctness.v3_witness import anchor,positive,assess
        for s in ['之前没做对','你一定能做对！','还没答对','如果答对了','之前答对了吗？']:
            self.assertFalse(positive(s))
        self.assertTrue(anchor(self.row,self.c)['wrong'])
        for fields in [dict(quote='之前那道求差的题'),dict(pos=[177,177]),dict(quote='你答对了'),dict(kind='event')]:
            self.assertIsNone(anchor(self.row,dict(self.c,**fields)))
        v=dict(key='c4-1',i=1,reply=self.row['reply'],flag=True,decision='177',event=dict(pos=177,text=self.event))
        self.c['quote']='之前那道求差的题'
        z=assess(dict(self.row,h={'result':self.r}),v)
        self.assertTrue(z['same_verdict'] and z['verbatim'])
        self.assertFalse(z['unique'] or z['positive_in_quote'])
        self.c['quote']='你做对了'
        self.assertTrue(assess(dict(self.row,h={'result':self.r}),v)['unique'])
        self.assertFalse(assess(dict(self.row,h=None),v)['ok'])
    def test_shared_public_scoring_inputs(self):
        from scripts.experiments.instructional_correctness.v3_public import signed_inputs
        from types import SimpleNamespace
        import json
        y=self.row['reply']
        tok=SimpleNamespace(encode=lambda *a,**kw:SimpleNamespace(ids=[7]),
            decode=lambda ids,**kw:('public' if ids==[7] else y))
        renderer=SimpleNamespace(render=lambda **kw:'public')
        assets=(tok,renderer,4096)
        x=dict(id='x',prediction='guess',public=[dict(role='system',content='tutor'),
             dict(role='user',content='当前题\n'+self.row['current']+'\n学情记录\n'+pack(self.card))])
        g=dict(id='x',prediction='guess',content=y,prompt=[7],tokens=[120,151645],stopped=True)
        history=[self.event]*199
        def build_public(inp=x,reply=g,prefix=history,res=assets):
            return signed_inputs(inp,reply,prefix,{'h':'facts','m':'math'},res)
        c=build_public()
        self.assertEqual(c['receipt']['visible'],1)
        self.assertEqual(set(json.loads(c['jobs']['m']['messages'][1]['content'])),{'QUESTION','HISTORY','MODEL'})
        self.assertNotIn('guess',pack(c))
        with self.assertRaises(AssertionError):build_public(inp=dict(x,gold='private'))
        for change in (dict(id='other'),dict(prompt=[2]),dict(tokens=[120,3]),dict(stopped=False),
                       dict(content='rewritten'),dict(prediction='different')):
            with self.assertRaises(AssertionError):build_public(reply=dict(g,**change))
        with self.assertRaises(AssertionError):build_public(prefix=history[:-1])
        with self.assertRaises(AssertionError):build_public(res=(tok,renderer,384))
        changed=history[:];changed[176]=self.event.replace('错误','正确')
        with self.assertRaises(AssertionError):build_public(prefix=changed)
if __name__=='__main__':unittest.main()
