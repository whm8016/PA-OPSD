import unittest
import torch
from scripts.experiments.study_cards.math_weight.learn import objective,weights
from scripts.experiments.study_cards.math_weight.pack import candidate

class FakeTok:
    def decode(self,a):return ''.join(map(chr,a))

def reply(text):
    return dict(text=text,tokens=list(map(ord,text))+[151645],safe=True,refs=['7'])

class TestMathWeight(unittest.TestCase):
    def test_weights(self):
        for s,t in [(1.,1.),(2.,3.),(3.,2.)]:
            self.assertEqual(weights('equal',s,t),(.5,.5))
            a,b=weights('math',s,t)
            self.assertAlmostEqual(a+b,1)
            self.assertEqual(a>b,s>t)
        with self.assertRaises(AssertionError):weights('math',float('nan'),1.)

    def test_mask_shift(self):
        v=torch.linspace(-2,2,40,dtype=torch.double).reshape(8,5).requires_grad_()
        y=torch.tensor([1,2,3,0,4])
        z=v[2:7] # 3 prompt tokens, positions 2 to 6 predict each target
        loss=objective(z,y,2,.9/4)
        loss.backward()
        self.assertEqual(v.grad[:4].count_nonzero(),0)
        self.assertEqual(v.grad[7].count_nonzero(),0)
        ref=v.detach()[4:7].softmax(-1)
        ref[range(3),[3,0,4]]-=1
        torch.testing.assert_close(v.grad[4:7],ref*.9/12)
        self.assertGreater(v.grad[6].norm(),0)

    def test_equal_per_student(self):
        for n in [1,4]:
            for k in [2,9]:
                z=torch.zeros(10,4)
                y=torch.arange(10)%4
                loss=sum(objective(z,y,k,w/n) for _ in range(n) for w in weights('math',-2.,2.))
                self.assertAlmostEqual(loss.item(),torch.tensor(4.).log().item(),places=5)
    def test_match(self):
        a=reply('Hi[7]abcdefghijklm')
        b=reply('Hi[7]nopqrstuvwxyz')
        self.assertEqual(candidate(a,b,FakeTok()),5)
        self.assertEqual(candidate(a,reply('Yo[7]abcdefghijklm'),FakeTok()),'prefix')
        self.assertEqual(candidate(a,reply('Hi[7]n'),FakeTok()),'short')
        self.assertEqual(candidate(a,a,FakeTok()),'duplicate')
        self.assertEqual(candidate(a,dict(b,safe=False),FakeTok()),'cite')
        self.assertEqual(candidate(a,dict(b,refs=['8']),FakeTok()),'cite')
