"""Edge cases shared with the archived selection procedure."""
import unittest
import numpy as np
from scripts.experiments.study_cards.dual_transfer.freeze import choose,MAIN,POOLS,NAMES
from scripts.experiments.study_cards.dual_transfer.score import contrast
from scripts.experiments.study_cards.dual_transfer.audit import compare,recompute

def part():
    return dict(hashes=list('abbd'),flags=[{'refs':['1']},{'refs':['1']},{'refs':['1']},{'refs':['1']}],
                blind=False,math=[0,1,1,-1],ped=[0,.1,.1,1],texts=list('abbd'))
class TransferChecks(unittest.TestCase):
    def test_dup(self):
        z=part()
        for order,expected in [(False,1),(True,2)]:
            x=choose(z,[0,1,2,3],[1.,1.,0.],order)
            self.assertEqual(x['choice']['dual'],expected)
            self.assertEqual(x['choice']['on_ped'],3)
            self.assertEqual(recompute(z,[0,1,2,3],order),[3,expected])
    def test_different_refs(self):
        z=part()
        z['flags'][-1]['refs']=['1','1']
        self.assertEqual(choose(z,[0,1,2,3],[1.,1.,0.])['choice']['on_ped'],1)
    def test_image(self):
        z=part();z['blind']=True
        self.assertEqual(set(choose(z,[0,1,2,3],[1.,1.,0.])['choice'].values()),{0})
    def test_lost(self):
        z=part()
        self.assertEqual(choose(z,[0,3],[1.,1.,0.])['choice']['on_ped'],0)
    def test_score_source(self):
        z=part()
        z.update(sources=[NAMES[i] for i in [0,1,1,3]],scores=[None]*4,use={'a':{'choice':{'x':1,'y':2}},'b':{'choice':{'x':3,'y':0}}})
        result=contrast(z,['a','b'],'x','y')
        np.testing.assert_allclose(result[0][:,4],[-2.,2.])
        self.assertEqual(result[3],1)
        np.testing.assert_allclose(compare([('a',None,-1),('a',None,.5),('b',None,.5)]),[-2.,2.])
    def test_balance(self):
        self.assertEqual(len(MAIN),6)
        for j in range(7):self.assertEqual(sum(j in POOLS[k] for k in MAIN),5 if j else 6)

class ExpectedChoiceTests(unittest.TestCase):
    def test_change_mass(self):
        z=part()
        z.update(sources=NAMES[:4],scores=[None]*4,use={'all':{'choice':{'parent':0},'pool':[1,2,3]}})
        values,valid,wl,n,d=contrast(z,['all'],'coin','parent')
        self.assertAlmostEqual(n,1)
        self.assertAlmostEqual(d,1/3)
        np.testing.assert_allclose(values[:,4],[-4.,4.])
    def test_source_prior_only(self):
        from scripts.experiments.study_cards.dual_transfer.check_source import direct
        texts=[['a','b','c','d','e','f']]*5
        values=[[1,2,3,4,5,1]]*5
        checks=direct(values,texts,values,False)
        np.testing.assert_allclose(checks['bounds'],[0,0])
