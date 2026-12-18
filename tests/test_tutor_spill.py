import unittest
from scripts.experiments.tutor_spill.train import intervention,match,torch
from scripts.experiments.tutor_spill.measure import relative,diff_ci,np

class TestSpill(unittest.TestCase):
    def test_matching(self):
        self.assertEqual(match([8,7,9],7),[(1,2)])
        self.assertEqual(match([7,7,7,9],7),[(0,3)])
        self.assertEqual(match([7],7),[])
        self.assertEqual(match([7,1,7,1],7),[(0,1),(2,3)])
    def test_derivative(self):
        y=torch.tensor([1,1,0,0])
        for sites in [[0,1],[2,3]]:
            x=torch.tensor([[2.,1.],[.8,.4],[.1,.2],[1.,2.]],requires_grad=True)
            a=intervention(x,sites,1)
            self.assertTrue(torch.equal(x,a))
            (-torch.log_softmax(a,dim=1)[range(4),y].mean()).backward()
            base=(x.detach().softmax(1)-torch.eye(2)[y])/4
            base[sites,1]=0
            torch.testing.assert_close(x.grad,base)
    def test_shift(self):
        z=np.arange(20).reshape(2,10)
        np.testing.assert_allclose(relative(z),relative(z+20))
        for j in range(10):
            np.testing.assert_allclose(relative(z)[:,j],z[:,j]-np.delete(z,j,1).mean(1))
    def test_group(self):
        y=np.ones((5,10,4));y[:,7,:]=29
        v=diff_ci(y,np.ones((10,4),bool),['x','x','y','y'])
        self.assertEqual(v['others']['ci'],[1,1])
        self.assertEqual(v['seven']['ci'],[29,29])
    def test_cross_distinct(self):
        from scripts.experiments.tutor_spill.cross import other_questions,swap_gradient
        t={'lens':torch.tensor([1,3,1]*3),'y':torch.zeros(15,dtype=torch.long)}
        t['y'][1:3]=22
        t['y'][6]=22
        pairs=other_questions(t,7,[dict(j=0,positive=a,token=a-1) for a in [1,2]],[0,2])
        self.assertEqual(pairs,[(1,7),(2,8)])
        g=torch.arange(45,dtype=torch.float).view(15,3)
        m=swap_gradient(g,pairs,1)
        self.assertTrue(torch.equal(swap_gradient(m,pairs,1),g))
        self.assertTrue(torch.equal(m.sum(0),g.sum(0)))
        self.assertTrue(torch.equal(m[:,0],g[:,0]))
    def test_kl_calibration(self):
        from scripts.experiments.tutor_spill.calibrate import solve,scalar,divergences
        z=torch.tensor([[1.,-2.,3.,4.],[1.,0.,1.,2.],[-1.,3.,4.,-2.]],dtype=torch.double)
        d=z[:,:2]*.7
        compressed=torch.cat([z[:,:2],z[:,2:].logsumexp(1,keepdim=True)],1).log_softmax(1)
        off,steps=solve(compressed,d)
        q=z.clone()
        q[:,:2]+=d+off
        actual=(z.softmax(1)*(z.log_softmax(1)-q.log_softmax(1))).sum(1)
        torch.testing.assert_close(actual,divergences(compressed,d+off))
        torch.testing.assert_close(q.softmax(1)[:,:2].mean(0),z.softmax(1)[:,:2].mean(0))
        scale=scalar(compressed,d,actual.mean().item())
        torch.testing.assert_close(divergences(compressed,d*scale).mean(),actual.mean())
        self.assertLess(steps[-1]['rel'],1e-8)
    def test_repeat(self):
        from scripts.experiments.tutor_spill.panel import tripled
        self.assertTrue(tripled([0]+[1,2,3]*3))
        self.assertFalse(tripled([1,2,3]*2+[1,2,4]))
if __name__=='__main__':unittest.main()
