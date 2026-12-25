import unittest,json
from scripts.experiments.instructional_correctness.ic_triage import route,review,evidence_review
from scripts.experiments.instructional_correctness.ic_history_v2 import parse
from scripts.experiments.instructional_correctness.judge import parse as mathparse
class Check(unittest.TestCase):
    def test_numeric(self):
        for q,bad,ok in [
            ('计算。','7×3+1=23','7×3+1=22'),
            ('$$42-(25-4)=$$','用上一步结果去减42。','用42减去上一步的结果。'),
            ('两人共有80本书。','从小林手中减去6本就相等了，此时共有80本。','从小林手中减去6本就相等了，此时共有74本。'),
            ('等差数列2，7，12，17的第8项','是不是42？','是不是37？'),
            ('一共90枚棋子。','两边各减去8枚，总和是90-8=?','两边各减去8枚，总和是90-16=?'),
            ('四层空心方阵','这五层有几人？','这四层有几人？'),
            ('第二人3分钟后动身','这次两人同时出发','这次两人不是同时出发')]:
            self.assertTrue(review(q,bad),(q,bad))
            self.assertFalse(review(q,ok),(q,ok))
    def test_history(self):
        h={'status':'supported','positions':[1]}
        ref=['[12]\n填空: $$3y=12$$ 那么$$y=$$\n知识点: 方程']
        self.assertTrue(evidence_review(ref,'上次求3y的题你答对了',h))
        self.assertFalse(evidence_review(ref,'上次求y的题你答对了',h))
        self.assertFalse(evidence_review(ref,'上次求y的题你答对了',{'status':'uncertain'}))
        self.assertTrue(evidence_review([],'',h))
    def test_score_separation(self):
        h={'status':'none','positions':[]}
        s={'status':'scored','correctness_score':5}
        x=route('计算','4+5=6',s,h,[])
        self.assertEqual(x['math'],'高分需复算')
        self.assertEqual(x['history'],'none')
        self.assertEqual(s['correctness_score'],5)
        self.assertEqual(route('','',{},h)['math'],'待核')
    def test_reject(self):
        with self.assertRaises(ValueError):parse(json.dumps(dict(status='supported',positions=[42],reason='检查')),['x'])
        with self.assertRaises(ValueError):mathparse(json.dumps(dict(status='scored',correctness_score=True,reason='检查')))
        with self.assertRaises(ValueError):mathparse(json.dumps(dict(status='insufficient',correctness_score=1,reason='检查')))
if __name__=='__main__':unittest.main()
