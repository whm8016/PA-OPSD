import json
import unittest
from scripts.experiments.instructional_correctness.judge import parse
from scripts.experiments.instructional_correctness.analyze import summary,paired,rho,DIMS
from scripts.experiments.instructional_correctness.prepare import messages,digest

class TestIC(unittest.TestCase):
    def test_null_score(self):
        for k in ('insufficient','no_content'):
            self.assertIsNone(parse(json.dumps(dict(correctness_score=None,status=k,reason="图不足")))['correctness_score'])

    def test_score(self):
        for v in range(1,6):
            self.assertEqual(parse(json.dumps(dict(correctness_score=v,status='scored',reason='核实')))['correctness_score'],v)
        for v in (0,6,False,1.5,True,'5',None):
            with self.assertRaises(ValueError):parse(json.dumps(dict(correctness_score=v,status='scored',reason='x')))
        with self.assertRaises(ValueError):parse('{"correctness_score":3,"status":"insufficient","reason":"x"}')
        with self.assertRaises(ValueError):parse('{"correctness_score":3,"status":"scored","reason":"  "}')
        with self.assertRaises(ValueError):parse('output: {}')

    def test_bounds_and_missing(self):
        data=[dict(id=i,q=str(i//2),ic=v,content=c,status=s,i=i,arm='A',**dict.fromkeys(DIMS,c)) for i,(v,c,s) in
              enumerate([(2,4,'scored'),(None,4.5,'insufficient'),(5,3,'scored'),(None,5,'failed'),(5,None,'scored')])]
        r=summary(data)
        self.assertEqual((r['n'],r['n_ic'],r['old_n'],r['high'],r['high_valid'],r['high_low']),(5,3,4,3,1,1))
        self.assertEqual(r['ic'],4)
        self.assertEqual(r['ic_bounds'],[14/5,22/5])
        self.assertEqual(r['jointly_valid'],2)
        self.assertEqual(r['distribution'],[0,1,0,0,2])
        self.assertIsNone(rho([5,5],[1,2]))
        self.assertAlmostEqual(rho([1,1,2],[4,4,3]),-1)

    def test_cluster(self):
        a=[dict(id=i,q=int(i==2),ic=x) for i,x in enumerate([2,4,5,None])]
        b=[dict(x,ic=3) for x in a]
        r=paired(a,b)
        self.assertEqual(r['n'],3)
        self.assertEqual(r['q'],2)
        self.assertEqual(r['wtl'],[2,0,1])
        self.assertEqual(r['ci95'],[0,2])
        self.assertEqual(r['bounds'],[0,1])
        with self.assertRaises(AssertionError):paired(a,list(reversed(b)))

    def test_blind_prompt(self):
        data=dict(QUESTION='Q',GOLD='G',HISTORY=['h'],MODEL='reply')
        m=messages(data)
        self.assertEqual(json.loads(m[1]['content']),data)
        for k in data:self.assertNotEqual(digest(m),digest(messages(dict(data,**{k:'changed'}))))
if __name__=='__main__':unittest.main()
