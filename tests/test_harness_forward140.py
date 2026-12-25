"""No evaluation data, model, external API, subprocess, or credential usage."""
from pathlib import Path
import tempfile
import unittest
from scripts.experiments.harness_forward140.paired_metrics import features,paired,summary,DIMS
from scripts.experiments.harness_forward140.checks import marks,RISKS

def ex(f='',e=('√',),score=3,history=True,stopped=True):
    r=['A\n结果: '+('正确' if v=='√' else '错误') for v in e]
    return features(dict(tokens=192,stopped=stopped,prompt_len=111,card=r,tied=0,content='a',
        scores={**{k+'_score':score for k in DIMS},'overall_score':5},
        mark=dict(history=history,evidence=r,risk=bool(set(f)&RISKS),flags=f)))

def t(qid,a,b):
    return dict(qid=qid,arms={'old':{'metrics':a},'new':{'metrics':b}})

class TestForward140(unittest.TestCase):
    def test_units(self):
        a=ex('RQ',('×',))
        self.assertTrue(a['risk'] and a['wrong_credited'] and not a['right_rejected'])
        self.assertEqual(a['content'],3)
        self.assertEqual(a['overall'],5)
        self.assertEqual(a['visible_tokens'],191)
        self.assertTrue(a['limit'] and not a['not_stopped'])
        ag=summary([a,ex('U'),ex(history=False,e=()),ex('W')])
        self.assertEqual((ag['count']['risk'],ag['count']['certain'],ag['count']['broad']),(1,1,2))
        self.assertEqual(ag['conditional']['risk'],1/3)
        self.assertEqual(ag['mean']['risk'],.25)
    def test_missing_and_ambiguous(self):
        self.assertIsNone(summary([ex(history=False,e=())])['conditional']['risk'])
        self.assertTrue(ex('X',e=())['no_target'])
        with self.assertRaises(AssertionError):ex('R',e=('×','√'))
        with self.assertRaises(AssertionError):ex('X',e=(),history=False)
    def test_evidence_must_be_visible(self):
        data=[dict(i=1,stems=['x','y'],replies=[dict(label='1a',positions=[1],content='x')])]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.txt'
            p.write_text('1 H2R',encoding='utf8')
            with self.assertRaises(AssertionError):marks(p,data)
            p.write_text('1 H1R |a 原始记录为错答',encoding='utf8')
            self.assertEqual(marks(p,data)['1a']['evidence'],['x'])
    def test_pair_and_cluster(self):
        # Two tied students share one problem. Cluster sampling cannot split the tied pair.
        examples=[t(3,ex('R'),ex(score=4)),t(3,ex('R'),ex(score=4)),t(9,ex(),ex('R',score=2))]
        p=paired(examples,repeats=1000)
        self.assertEqual(p['clusters'],2)
        self.assertEqual(p['metrics']['content']['delta'],1/3)
        self.assertEqual(p['metrics']['risk']['delta'],-1/3)
        self.assertEqual(p['metrics']['risk']['ci'],[-1.,1.])
        self.assertEqual(p['metrics']['risk']['down'],2)
        self.assertEqual(p['metrics']['risk']['up'],1)
        self.assertEqual(p,paired(examples,repeats=1000))
        q=paired([t(9,ex(),ex(score=4)),t(9,ex('Q'),ex())],repeats=1000)
        self.assertEqual(q['metrics']['content']['ci'],[.5,.5])
        self.assertEqual(q['metrics']['risk']['ci'],[-.5,-.5])
if __name__=='__main__':unittest.main()
