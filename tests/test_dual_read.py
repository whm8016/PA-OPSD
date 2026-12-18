import unittest
from scripts.experiments.study_cards.dual_read.freeze import select,pairvote
from scripts.experiments.study_cards.dual_read.evaluate import ranges,coef,interval,primary,NAMES
import numpy as np

class DualReadTests(unittest.TestCase):
    def choose(self,m,p,refs=None):
        return select([['1']]*len(m) if refs is None else refs,m,p,list('abcdef')[:len(m)])
    def test_conflict(self):
        a=self.choose([0,1,-1],[0,-1,1])
        self.assertEqual(a['choices']['dual'],0)
        self.assertEqual(a['pool'],[0])
        self.assertEqual([a['choices'][k] for k in ('math','ped')],[1,2])
        self.assertEqual(pairvote([0,1],[1,0])['vote'],'split')
    def test_strict(self):
        a=self.choose([1,1,2],[1,2,1])
        self.assertEqual(a['choices']['dual'],0)
        self.assertEqual(pairvote([2,2],[1,0])['vote'],'tie')
    def test_compromise(self):
        a=self.choose([0,3,2,1],[0,1,2,3])
        self.assertEqual(a['choices']['dual'],2)
        self.assertEqual(a['pool'],[1,2,3])
    def test_refs(self):
        a=self.choose([0,4,2,1],[0,4,2,1],[['1','2'],['2','1'],['1','2','2'],['1','2']])
        self.assertEqual(a['allowed'],[0,3])
        self.assertEqual(a['choices']['dual'],3)
        self.assertEqual(a['choices']['loose'],1)
    def test_multiplicity(self):
        a=self.choose([0,3,1],[0,3,1])
        d={'scores':{n:None for n in NAMES},'multi':[a]}
        w=coef(d,'dual','coin',[0])
        self.assertEqual(ranges(d,w),[-2.,2.])
        self.assertEqual(ranges(d,coef(d,'dual','ped',[0])),[0.,0.])
    def test_clusters(self):
        r=interval([{'qid':'a'}]*2,[1,0])
        self.assertEqual(r['ci'],[.5,.5])
        self.assertEqual(r['q'],1)
    def test_no_changes(self):
        z=dict(qid='a',scores={NAMES[0]:None},source={'parent':NAMES[0],'dual':NAMES[0]})
        r=primary([z],'dual')
        self.assertIsNone(r['switch'])
        self.assertIsNone(r['both'])
        np.testing.assert_array_equal(r['full']['bounds'],np.zeros((2,6)))
    def test_permute(self):
        s=[0.,.5,2.,1.];p=[0.,.7,.2,.6];h=list('abcd');u=[3,0,2,1]
        j=select([[]]*4,s,p,h)['choices']['dual']
        k=select([[]]*4,[s[i] for i in u],[p[i] for i in u],[h[i] for i in u],1)['choices']['dual']
        self.assertEqual(j,u[k])

class CalibrationTests(unittest.TestCase):
    def test_optimize(self):
        from scripts.experiments.study_cards.dual_read.calibrate import optimize
        x=np.array([[1.,-1.,0.],[1.,1.,0.],[1.,0.,0.]])
        w,proof=optimize(x)
        self.assertGreater(w[0],0)
        self.assertLess(proof['loss'],proof['first'])
        self.assertLess(proof['final'],1e-9)
        np.testing.assert_allclose(w[1:],0,atol=1e-10)
    def test_denominator(self):
        from scripts.experiments.study_cards.dual_read.calibrate import objective
        x=np.array([[1.,-1.,0.],[1.,1.,0.],[1.,0.,0.]])
        w=np.array([2.,.1,-.3])
        for a,b in zip(objective(x,w),objective(np.vstack([x,x]),w)):
            np.testing.assert_allclose(a,b)
    def test_pair_labels(self):
        from scripts.experiments.study_cards.dual_read.evaluate import math_eval
        rows=[dict(j=0,image=False,qid='a',h=list('0123456789'),
                   pairs={k:pairvote([1,1],[0,1]) for k in ['old','blank','hint']})]
        names=['oldjoint314','oldsft314','joint314','sft314','blankjoint','blanksft']
        labels={0:dict(q='a',arms={k:dict(hash=str(j),label='E' if not j%2 else 'P') for j,k in enumerate(names,2) if j<4})}
        for j,k in enumerate(names[2:],6):
            labels[0]['arms'][k]=dict(hash=str(j),label='E' if not j%2 else 'P')
        ans,_=math_eval(rows,labels)
        self.assertEqual(ans['new']['all']['math']['hits'],1)
        self.assertEqual(ans['total']['all']['ped']['hits'],3)
        self.assertEqual(ans['total']['all']['dual']['hits'],0)
