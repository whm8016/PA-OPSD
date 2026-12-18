import unittest,json
from scripts.experiments.study_cards.time_binding.pack import select,alter,KEYS,H,split,q,date,prompt

class TinyTokenizer:
    def encode(self,text,add_special_tokens):
        from types import SimpleNamespace
        return SimpleNamespace(ids=list(text.encode()))

def sample(far='2026-01-01T12:00:00',near='2026-01-02T11:50:00',extra=()):
    c={H:['[101]\n时间: '+near+'\n结果: 正确','[202]\n时间: '+far+'\n结果: 错误',*extra],'正确数':1}
    p=[dict(role='system',content='提示'),dict(role='user',content='当前题\n[303]\n时间: 2026-01-02T12:00:00\n学情记录\n'+json.dumps(c,ensure_ascii=False)+'\n预测诊断：未知')]
    return dict(public=p,prompt=prompt(TinyTokenizer(),p))

class TestBinding(unittest.TestCase):
    def test_complement(self):
        pairs=[alter(sample(),k,TinyTokenizer()) for k in KEYS]
        self.assertEqual([(x['near'],x['i']) for x in pairs],[(True,0),(False,0),(True,1),(False,1)])
        self.assertTrue(all(x['strict'] and x['right']=='101' for x in pairs))
        self.assertEqual(len({tuple(x['prompt']) for x in pairs}),4)
        self.assertEqual(split(pairs[0])[1][H],split(pairs[2])[1][H][::-1])
    def test_boundary(self):
        self.assertFalse(select(sample(near='2026-01-02T11:00:00'))['strict'])
        self.assertFalse(select(sample(far='2026-01-01T12:00:01'))['strict'])
        self.assertIsNone(select(sample(far='2026-01-02T04:00:00')))
        with self.assertRaises(AssertionError):select(sample(near='2026-01-02T12:00:00'))
    def test_conflict(self):
        for ans in ['错误','正确']:
            self.assertIsNone(select(sample(extra=['[101]\n时间: 2026-01-01T10:00:00\n结果: '+ans])))
    def test_causal_loss(self):
        import torch
        from scripts.experiments.study_cards.time_binding.learn import objective
        x=torch.zeros((8,10),requires_grad=True,dtype=torch.float64)
        y=torch.arange(8)
        objective(x,y,3,0.25).backward()
        self.assertEqual(x.grad[:3].count_nonzero().item(),0)
        self.assertAlmostEqual(x.grad[3,3].item(),-0.9/8)
        self.assertAlmostEqual(x.grad[4,4].item(),-0.9/32)
        self.assertAlmostEqual(x.grad[-1,-1].item(),0.1/32)
