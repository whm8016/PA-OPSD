"""Run locally with the project's verified V4 bundle. No model generation."""
from unittest import TestCase,main
from pathlib import Path
from copy import deepcopy
from scripts.experiments.history_retrieval420.v5_candidate import Harness,transform,vis

BUNDLE=Path('outputs/pa_opsd/harness_rank_20261223_r1/final02/bundle')
def event(num,question,tag,time='12:00:00',right=False):
    return f'[{num}]\n填空: {question}\n知识点: {tag}\n时间: 2024-01-01T{time}\n结果: '+('正确' if right else '错误')

class V5Checks(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h=Harness(BUNDLE)
        cls.cur=event(801,'一个多边形的内角和是900°，这是几边形？','内角和')
        cls.prev=event(802,'八边形的内角和是多少度？','形状','11:59:59',True)
    def row(self,*prev):
        return dict(sample_id='demo',question_info=self.cur,history_info=list(prev))
    def test_unseen(self):
        row=self.row(self.prev)
        v4=self.h.v4.predict(row);before=deepcopy(v4)
        z=transform(row,v4)
        self.assertEqual(before,v4)
        self.assertEqual(z['main'],[1])
        self.assertEqual(z['prediction'],v4['prediction'])
        self.assertNotEqual(z['protocol'],v4['protocol'])
        self.assertEqual(vis.parse(z['public'])[1][vis.HIST],[self.prev])
        self.assertEqual(self.h.predict(row)['public'],z['public'])
    def test_ordered_tie(self):
        z=self.h.predict(self.row(self.prev.replace('11:59:59','12:00:00')))
        self.assertEqual(vis.parse(z['public'])[1][vis.TIED],[1])
    def test_invalid_prefix(self):
        for h in [(self.prev.replace('11:59:59','12:00:01'),),(self.prev,self.prev.replace('11:59:59','11:59:58')),(self.prev+'\n教师: xx',)]:
            with self.assertRaises(ValueError):self.h.predict(self.row(*h))
    def test_empty_no_false_matches(self):
        for r in (self.row(),self.row(self.prev.replace('802','801')),self.row(self.prev.replace('八边形','question_802-image_1八边形')),self.row(self.prev.replace('内角和','外角和'))):
            self.assertFalse(self.h.predict(r)['positions'])
    def test_duplicate_event(self):
        r=self.row(self.prev.replace('11:59:59','11:59:58'),self.prev.replace('正确','错误'))
        z=self.h.predict(r)
        self.assertEqual(z['positions'],[2])
        self.assertTrue(vis.parse(z['public'])[1][vis.HIST][0].endswith('错误'))
    def test_private_exclusion(self):
        r=self.row(self.prev)
        msg=self.h.predict(r)['public']
        self.assertEqual(msg,self.h.predict(dict(**r,gold='secret',content='secret',teacher='secret'))['public'])
        self.assertNotIn('secret',str(msg))
    def test_review_uses_actual_public(self):
        r=self.row(self.prev)
        z=self.h.predict(r)
        answer='之前的八边形内角和你做对过。'
        self.assertEqual(self.h.check(r,z,answer)['content'],answer)
        z['public'][1]['content']+='added'
        with self.assertRaises(ValueError):self.h.check(r,z,answer)
    def test_projection(self):
        r=self.row(event(812,'三角形的三个角中已知两个角，求另一个角。','内角和','11:58:00'),self.prev)
        z=self.h.predict(r)
        self.assertEqual(z['positions'],[1,2])
        self.assertEqual(transform(r,self.h.v4.predict(r),'candidate','first')['positions'],[1])
        self.assertEqual(transform(r,self.h.v4.predict(r),'candidate','main')['positions'],[1,2])
    def test_conflict(self):
        now=event(8001,'判断平行四边形底边上的高。','测量, 面积')
        previous=event(8002,'长方形的周长和宽已知，求长。','测量, 周长')
        r=dict(sample_id='different',question_info=now,history_info=[previous])
        self.assertEqual(self.h.v4.predict(r)['positions'],[1])
        self.assertEqual(self.h.predict(r)['positions'],[])
if __name__=='__main__': main()
