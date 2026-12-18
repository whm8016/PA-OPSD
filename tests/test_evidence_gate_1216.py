import unittest, torch
from scripts.experiments.study_cards.evidence_gate.panel import BASE,read,choose,split,H,q,facts
from scripts.experiments.study_cards.evidence_gate.learn import objective

class EvidenceGate(unittest.TestCase):
    def test_derivative(self):
        for size in (7,10,11):
            for n in (2,4):
                z=torch.randn(size,35,dtype=torch.float64,requires_grad=True)
                y=torch.arange(size)
                loss=objective(z,y,3,.25/n)
                logp=z.log_softmax(-1)
                w=torch.zeros(size,dtype=z.dtype)
                w[3]=1/(8*n);w[4:]=1/(8*n*(size-4))
                torch.testing.assert_close(loss,-(logp.diagonal()*w).sum())
                loss.backward()
                ref=z.detach().softmax(-1)
                ref.diagonal().sub_(1)
                torch.testing.assert_close(z.grad,ref*w[:,None])
                self.assertFalse(z.grad[:3].any())
    def test_arms(self):
        students=read(BASE/'panel01/train.jsonl')
        self.assertEqual(len(students),42)
        for x in students:
            a,b=[choose(x,arm) for arm in ('plain','paired')]
            self.assertEqual(a[:2],b[:2])
            for j,(u,v) in enumerate(zip(a,b,strict=True)):
                self.assertEqual(u['tokens'],v['tokens'])
                self.assertEqual(split(u)[::2],split(v)[::2])
                self.assertEqual(u['prompt']==v['prompt'],j<2)
                self.assertTrue(split(u)[1][H])
                self.assertEqual(bool(split(v)[1][H]),j<2)
                if j<2:self.assertEqual(facts(v)[1],{v['right']})
                else:self.assertEqual(v['tokens'],[30709,101181,3837,97639,60726,50930,106367])
if __name__=='__main__':unittest.main()
