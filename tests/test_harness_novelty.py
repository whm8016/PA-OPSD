import unittest
from scripts.experiments.study_cards.harness.novelty.fit import *
from scripts.experiments.study_cards.harness.novelty.score import metrics

class NoveltyTests(unittest.TestCase):
    def test_restrict(self):
        for a in (C,R):
            self.assertEqual(set(rules(a,{k:T for k in METHODS},P).values()),{a})
        self.assertEqual(rules(P,{k:T for k in METHODS},P)['agree'],P)
        self.assertEqual(rules(P,{k:T for k in METHODS},T)['agree'],T)
    def test_form(self):
        def item(n):return f'[123]\n填空: 小明的{n}个苹果是小红的2倍\n知识点: 倍数'
        self.assertEqual(form(item(3))[0],form(item(9))[0])
        self.assertEqual(form(item(3))[1],form(item(9))[1])
    def test_gradient(self):
        x=csr_matrix([[1.,-.2],[.5,1.],[2.,0.],[1.3,-1.]])
        y=np.array([0,1,1,0])
        _,p=train(x,y,1,True)
        self.assertGreater(p['dist'],0)
        self.assertLess(abs(p['numeric']-p['init_grad']),1e-6)
    def test_labels(self):
        self.assertNotIn('released',METHODS)
        self.assertIn('base',METHODS)
        self.assertEqual(len({'released',*METHODS,'agree'}),6)
    def test_outcome(self):
        r=[dict(qid=str(j%8),gold=LABELS[j%4],old=P) for j in range(140)]
        y=[a['gold'] for a in r]
        v=metrics(r,y)
        self.assertEqual(v['correct'],140)
        np.testing.assert_array_equal(np.diag(v['matrix']),[35]*4)
