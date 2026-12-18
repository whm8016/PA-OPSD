import unittest
import numpy as np
from scripts.experiments.study_cards.step_guard.learn import objective,fit,folds,differences,rate
from scripts.experiments.study_cards.step_guard.choose import eligible,pick
from scripts.experiments.study_cards.step_guard.validate import newton_projected
from scripts.experiments.study_cards.harness.cross_scores import bounds

class TestStepGuard(unittest.TestCase):
    def test_pair_sign(self):
        x=np.array([1.,4.,3.,3.,2.,8.])
        np.testing.assert_array_equal(differences(x),[[3,1],[-1,-6]])
        self.assertEqual(rate(np.array([1,0,-2])),.5)
    def test_folds(self):
        q=np.array(list(map(str,range(43))))
        masks=folds(q)
        self.assertEqual([m.sum() for m in masks],[9,9,9,8,8])
        self.assertTrue(np.all(np.sum(masks,0)==1))
        with self.assertRaises(AssertionError):folds(np.repeat("1",43))
    def test_gradient(self):
        rng=np.random.default_rng(42)
        x=rng.normal(size=(18,9))
        w=rng.normal(size=9)
        d=rng.normal(size=9)
        delta=1.e-6
        v,g=objective(w,x,.01)
        approx=(objective(w+d*delta,x,.01)[0]-objective(w-d*delta,x,.01)[0])/(2*delta)
        self.assertAlmostEqual(g@d,approx,places=7)
        a,_=fit(x,.01)
        b,_=newton_projected(x,.01)
        np.testing.assert_allclose(x@a,x@b,atol=1.e-6)
    def test_reference(self):
        top="当前题\n[82]\n题面\n知识点: 计算\n时间: 2020-01-02\n结果: 错误"
        tail='\n学情记录\n{"可引用历史":["[61]\\n时间: 2020-01-01\\n结果: 正确"]}\n预测诊断：a'
        texts=['[61]和[61]','[61]','[61][82][61]','[62][61]','']
        opts,flags,image=eligible([{},dict(content=top+tail)],texts)
        self.assertEqual(opts,[0,2])
        self.assertTrue(flags[3]['outside'])
        self.assertEqual(pick([1,2,1,5,2],texts,opts),0)
        self.assertEqual(pick([1,2,3,5,2],texts,opts),2)
        self.assertEqual(eligible([{},dict(content=top.replace('题面','image_')+tail)],texts)[0],[0])
    def test_missing(self):
        row=dict(source={'a':'x','b':'x','c':'y'},scores={'x':None,'y':None})
        self.assertTrue(np.all(np.asarray(bounds(row,{'a':1,'b':-1}))==0))
        self.assertEqual(bounds(row,{'a':1,'c':-1})[0][4],-4)
if __name__=='__main__':unittest.main()
