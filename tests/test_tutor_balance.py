import unittest
from scripts.experiments.tutor_balance.objective import suffix,preference,head_logp,check_batch

class TestBalance(unittest.TestCase):
    def test_shift(self):
        t=dict(prompt=[8,9,10],chosen=[1,2,3,0],rejected=[1,4,0],prefix=1)
        self.assertEqual(suffix(t,'chosen'),([8,9,10,1,2,3],3,[2,3,0]))
        self.assertEqual(suffix(t,'rejected'),([8,9,10,1,4],3,[4,0]))
        for k in (0,2):
            with self.assertRaises(AssertionError):suffix(dict(t,prefix=k),'chosen')

    def test_hold(self):
        ts=[dict(kind=k,q=j,id=str(i)) for i,(k,j) in enumerate(zip('HMHHM',[1,2,2,3,4]))]
        fit,hold=check_batch(ts)
        self.assertEqual([x['q'] for x in fit+hold],[1,2,3,4])

    def test_loss(self):
        import torch
        for m,ref in [(.1,.1),(-.1,.2),(.2,-.15)]:
            a=torch.tensor(m,dtype=torch.float64,requires_grad=True)
            b=torch.nn.functional.softplus(-10*(a-ref))
            b.backward()
            val,dx=preference(m,ref)
            self.assertAlmostEqual(val,b.item(),places=11)
            self.assertAlmostEqual(dx,a.grad.item(),places=11)

    def test_gradient(self):
        import torch
        torch.manual_seed(1)
        head=torch.nn.Linear(7,31,bias=False).requires_grad_(False)
        h=torch.randn(16,7,requires_grad=True)
        y=[4,7,8,5,3,1,9]
        values,derivative=head_logp(head,h[9:],y,True,3)
        h[9:].backward(-5*derivative)
        g=h.grad.clone()
        self.assertEqual(torch.count_nonzero(g[:9]),0)
        h.grad=None
        labels=torch.tensor([-100]*9+y)
        loss=5*torch.nn.functional.cross_entropy(head(h),labels)
        loss.backward()
        self.assertTrue(torch.allclose(g,h.grad,atol=1e-6))
        self.assertAlmostEqual(-5*values.mean().item(),loss.item(),places=5)
        self.assertIsNone(head.weight.grad)

class TestUpdate(unittest.TestCase):
    def test_reference_update_and_refresh(self):
        from scripts.experiments.tutor_balance.evolve import advance,refresh
        import torch
        g=torch.eye(2)
        x=torch.zeros(2)
        y,v=advance(x,g,[.25,.75])
        self.assertAlmostEqual(y.norm().item(),.02)
        self.assertTrue(torch.equal(x,torch.zeros(2)))
        t=dict(i=1,kind='H',id='student',prompt=[9,8],prediction='x',chosen=[3,7,151645],rejected=[3,8,151645],
               refs=['701','701'],texts=['good','bad'],review=[{},{}],src=['a','b'])
        reply=dict(t,tokens=[3,7,9,151645],first='701',content='new')
        label=dict(H=True,M=False,U=False,D=False)
        data,event=refresh([t],[reply],{1:label})
        self.assertTrue(event[0]['use'])
        self.assertEqual(data[0]['prefix'],2)
        self.assertEqual(data[0]['chosen'],t['chosen'])
        self.assertEqual(data[0]['rejected'],reply['tokens'])
        for change in [None,dict(label,M=True),dict(label,H=False)]:
            self.assertEqual(refresh([t],[reply],{1:change})[0],[t])
        self.assertEqual(refresh([t],[dict(reply,first='502')],{1:label})[0],[t])

    def test_actual_panel(self):
        from scripts.experiments.tutor_balance.policy import rank_weights
        from scripts.experiments.tutor_balance.influence import questions
        from scripts.experiments.tutor_repair.task import rows,Path
        b=Path('outputs/pa_opsd/tutor_balance_20261217_r1')
        if not (b/'panel01/fit.jsonl').exists():self.skipTest('local panel required')
        ts=rows(b/'panel01/fit.jsonl')
        vs=rows(b/'panel01/eval.jsonl')
        self.assertTrue(all(not questions(t)&questions(u) for t in ts for u in vs))
        c=[[1.0 if i==j else (i+j)/20 for i in range(8)] for j in range(8)]
        w,alt,stats=rank_weights(ts,c)
        for tag in 'HM':
            want=[.05,.10,.15,.20]
            for z in (w,alt):
                self.assertEqual(sorted(z[j] for j,t in enumerate(ts) if t['kind']==tag),want)
        self.assertTrue(all(a!=b for a,b in zip(w,alt)))
        for j,t in enumerate(ts):
            for k in 'HM':
                ix=[i for i,u in enumerate(ts) if u['kind']==k and not questions(t)&questions(u)]
                self.assertAlmostEqual(stats[j][k],sum(c[j][i] for i in ix)/len(ix))
