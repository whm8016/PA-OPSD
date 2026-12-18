import unittest
from scripts.experiments.study_cards.time_binding.repair import propose
from scripts.experiments.study_cards.time_binding.selection import card_metrics
from scripts.experiments.study_cards.time_binding.full_audit import status
from scripts.experiments.study_cards.time_binding.pack import H
import json

def record(num,label='平均数',correct=True,date='2026-01-01'):
    return f'[{num}]\n知识点: 计算模块, {label}\n时间: {date}T10:00:00\n结果: '+('正确' if correct else '错误')
current=record(3,correct=False,date='2026-01-02')

class TestFull(unittest.TestCase):
    def test_same_qid(self):
        same=record(3);right=record(12)
        got,info=propose(current,[same,right],[same])
        self.assertEqual(got,[right])
        self.assertFalse(info['eligible'])
        self.assertEqual(info['slot'],0)
    def test_cannot_copy_recent(self):
        h=[record(1,'路程'),record(2,date='2026-01-02'),record(4,date='2026-01-03')]
        got,info=propose(current,h,h[:1])
        self.assertEqual(got,h[:1])
        self.assertFalse(info['raw_available'])
    def test_ambiguous(self):
        h=[record(1,'路程'),record(2),record(2,correct=False)]
        got,info=propose(current,h,h[:1])
        self.assertTrue(info['raw_available'])
        self.assertFalse(info['unambiguous'])
        self.assertEqual(got,h[:1])
    def test_do_not_change_eligible(self):
        h=[record(1),record(2)]
        got,info=propose(current,h,h[:1])
        self.assertEqual(got,h[:1])
        self.assertTrue(info['eligible'])
    def test_reference_not_necessarily_correct(self):
        h=[record(1),record(2,correct=False)]
        x=dict(public=[{},dict(content='当前题\n'+current+'\n学情记录\n'+json.dumps({H:h})+'\n预测诊断：x')],q='3')
        t=dict(A=dict(records=h),qid='3',refs=['2'])
        a=card_metrics(x,t,'重看[2]。')
        self.assertTrue(a['matched'])
        self.assertFalse(a['good'])
        self.assertFalse(a['leading'])
        self.assertEqual(a['expected'],.5)
        b=card_metrics(x,t,'[1]与[2]。')
        self.assertTrue(b['good'] and b['matched'] and b['other_only'])
        self.assertEqual(b['expected'],1.)
        self.assertTrue(status(x,'[1]与[2]。')['wrong'])
        self.assertFalse(status(x,'[1]与[2]。')['safe'])
