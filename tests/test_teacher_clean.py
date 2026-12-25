"""Offline checks only. No network or model calls."""
import unittest,json
from scripts.experiments.study_cards.teacher_clean.panel import (
    root,read,obj,raw,rv,epi,sha,seen,fields,select,stress,tr,arms
)
from scripts.experiments.study_cards.teacher_clean.cards import choose
from scripts.experiments.study_cards.teacher_clean.analysis import effect
from scripts.experiments.study_cards.classifier_content import unpack

class TeacherReview(unittest.TestCase):
    def test_all_slots(self):
        cases=read(root/'plan01/cases.jsonl')
        plan=obj(root/'plan01/plan.json')
        self.assertEqual(select()[0],plan['rows'])
        self.assertEqual(len(set(plan['rows'])-seen),48)
        self.assertEqual(len({x['qid'] for x in cases[:48]}),39)
        lookup={(t['i'],t['arm']):t for t in read(root/'plan01/tasks.jsonl')}
        self.assertEqual(len(lookup),203)
        for r in cases:
            i=r['row']
            self.assertEqual(len(r['slots']),1 if i in stress else 5)
            views={a:lookup[i,k] for a,k in r['slots'].items()}
            if i in stress:continue
            inp=epi[r['sample_id']]
            self.assertEqual(views['C']['chat'],inp['public'])
            self.assertEqual(views['E']['chat'],inp['teacher'])
            self.assertEqual(r['old'],rv[i-1]['target'])
            self.assertEqual(r['new'],tr[i-1]['selected'])
            self.assertEqual(views['N']==views['M'],not bool(r['new']))
            self.assertEqual(views['O']==views['N'],r['new']==r['old'])
            self.assertLessEqual(abs(len(views['N']['prompt'])-len(views['M']['prompt'])),1)
            self.assertTrue(all('关系提示' in views[a]['chat'][1]['content'] for a in 'ONM'))
    def test_cards(self):
        n=0
        for x,r in zip(read(root/'cards01/public.jsonl'),raw,strict=True):
            self.assertEqual(set(x),{'id','public'})
            self.assertEqual(x['id'],r['sample_id'])
            before=epi[x['id']]['public'];after=x['public']
            if after==before:continue
            n+=1
            c,h=unpack(r)
            def parsed(t):
                a,b=t[1]['content'].split('\n学情记录\n')
                j,z=b.split('\n预测诊断：')
                return t[0],a,json.loads(j),z
            orig=parsed(before);new=parsed(after)
            extra=new[2]['可引用历史'].pop()
            self.assertEqual(orig,new)
            self.assertIn(extra,h)
            self.assertNotIn(extra,orig[2]['可引用历史'])
            self.assertLess(fields(extra)['date'],fields(c)['date'])
            self.assertNotEqual(fields(extra)['qid'],fields(c)['qid'])
            self.assertEqual(fields(extra)['result'],'正确')
        self.assertEqual(n,60)
    def test_exclusions(self):
        c,h=unpack(raw[319]);r=fields(c);i=tr[319]['selected']
        t=next(t for t in h if fields(t)['qid']==i)
        links={(i,r['qid']):'变式',(r['qid'],r['qid']):'同构'}
        self.assertEqual(choose(c,[t],links),(i,0))
        bad=t.replace('结果: 正确','结果: 错误')
        same=t.replace(fields(t)['date'].isoformat(),r['date'].isoformat())
        self.assertEqual(choose(c,[t,bad],links),(None,None))
        self.assertEqual(choose(c,[same],links),(None,None))
        self.assertEqual(choose(c,[c.replace('错误','正确')],links),(None,None))
    def test_budget(self):
        m=obj(root/'authorization.json')
        self.assertEqual(m['plan'],sha(root/'plan01/plan.json'))
        self.assertEqual(m['cap'],224)
        self.assertEqual(obj(root/'plananchor01/plan.json')['cap'],0)
    def test_statistics(self):
        rows=[dict(qid=q,views=dict(M=dict(values=[v]*6,content='a'),N=dict(values=[3]*6,content='b'))) for q,v in [('a',4),('a',3),('b',1),('c',None)]]
        e=effect(rows,'M','N')
        self.assertEqual((e['n'],e['paired'],e['q']),(4,3,2))
        self.assertEqual(e['win_tie_loss'],[1,1,1])
        self.assertAlmostEqual(e['delta'][0],-1/3)
        self.assertEqual(e['bounds'],[-.75,.25])
