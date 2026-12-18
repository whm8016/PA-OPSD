import unittest
import numpy as np
from scripts.experiments.study_cards.plan_check.freeze import metrics,pick,unit,residual
from scripts.experiments.study_cards.plan_check.assess import summary
from scripts.experiments.study_cards.plan_check.learn import directions
from scripts.experiments.study_cards.harness.cross_scores import bounds

class TestPlanCheck(unittest.TestCase):
    def test_condition(self):
        x=np.array([[1.,0.,0.],[.5,1.,0.]])
        p=np.array([2.,1.,0.])
        q=np.array([1.,0.,0.])
        v=metrics(x,q,p,np.array([0.,-1.,0.]))
        np.testing.assert_allclose(v['residual'],[0.,1.])
        np.testing.assert_allclose(v['wrong'],[0.,-1.])
        np.testing.assert_allclose(residual(x,q)@q,0)
    def test_order(self):
        txt=['A','B','C']
        for s in ([1,2,3],[1,1,1]):
            a=pick(s,txt,range(3))
            b=pick(s[::-1],txt[::-1],range(3))
            self.assertEqual(txt[a],txt[::-1][b])
    def test_zero_center(self):
        rows=[dict(qid=str(i)) for i in range(6)]
        self.assertEqual(summary(rows,[1]*6,.5)['flip_p'],2/64)
        self.assertEqual(summary(rows,[1,0]*3,.5)['flip_p'],1)
        self.assertNotIn('flip_p',summary(rows,[1]*6))
        self.assertEqual(summary([dict(qid='z')]*6,[1]*6,.5)['flip_p'],1)
    def test_pairs(self):
        z={'source':{'a':'x','b':'x'},'scores':{'x':None}}
        for v in bounds(z,dict(a=1,b=-1)):np.testing.assert_allclose(v,0)
    def test_fit(self):
        g=np.random.default_rng(1216)
        t=unit(g.normal(size=(43,14)))
        q=unit(g.normal(size=(8,14)))
        d=g.normal(size=(43,14))
        v,w,p=directions(q,t,d)
        np.testing.assert_allclose(w.sum(1),1)
        np.testing.assert_allclose(p,0,atol=1e-12)
        np.testing.assert_allclose(v['global'][0],d.mean(0))
        np.testing.assert_allclose(v['inverse'],-v['conditional'])
        for r,u in enumerate(q):
            weight=np.array([np.dot(u,z)**4 for z in t])
            np.testing.assert_allclose(v['conditional'][r],np.average(d,weights=weight,axis=0))
        for k,s in directions(q[:1],t,-d)[0].items():
            np.testing.assert_allclose(s,-v[k][:1],atol=1e-12)

if __name__=='__main__':
    unittest.main()
