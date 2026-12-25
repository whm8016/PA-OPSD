"""Second lane diagnostic, ledger and paired-score invariants. Never send a request."""
import unittest
import numpy as np
from scripts.experiments.pedagogical_planning import paired as P, blind_review as B, judging_check as L
def score(v):
    return None if v is None else dict.fromkeys(P.FIELDS[:5],v)
def person(a,h,q=1):
    return dict(q=q,cluster=q,choice=dict(own='ask',total='hint',other='ask'),slots=dict(ask=2,hint=3,original=1),
                values=dict(ask=score(a),hint=score(h),original=score(3)))
class TestComparison(unittest.TestCase):
    def test_missing_shared(self):
        r=person(None,3)
        np.testing.assert_equal(P.effect(r,'own','other'),0)
        np.testing.assert_equal(P.effect(r,'own','total')[:,4],[-2,2])
        np.testing.assert_equal(P.effect(person(None,None),'own','total')[:,4],[-4,4])
        self.assertRaises(AssertionError,P.vector,score(0))
    def test_whole_clusters(self):
        g=[person(1,2),person(2,3),person(2,3,2)]
        w=P.boot_rows(g,1000)
        np.testing.assert_equal(w[:,0],w[:,1])
        np.testing.assert_allclose(w.sum(1),1)
        self.assertEqual(set(w[:,2]),{1.,1./3.,0.})
        a=P.contrasts(g,w,'own','total')
        self.assertEqual(a['nc'],2)
        self.assertEqual(a['stats']['overall_score']['negative'],3)
        np.testing.assert_allclose(a['stats']['overall_score']['ci'],[-1,-1])
    def test_identity(self):
        g=[person(4,None),person(5,1,2),person(3,4,3)]
        w=P.boot_rows(g,500)
        result=P.report_group(g,w)
        self.assertEqual(result['arms']['total']['valid'],2)
        z=result['deltas']['own-total']['stats']['overall_score']
        self.assertEqual((z['missing'],z['positive'],z['negative'],z['tied']),(1,1,1,0))
        self.assertEqual((z['lower'],z['upper']),(2/3,2))
        self.assertIsNone(z['mean'])
        self.assertEqual(result['deltas']['own-other']['stats']['overall_score']['tied'],3)
    def test_not_four_mean(self):
        a=score(1);a['overall_score']=5
        np.testing.assert_equal(P.vector(a),[1,1,1,1,5,1])
    def test_reviews(self):
        self.assertEqual(B.parse('HELT'),dict(action='H',math='E',leak=True,trace=True,repeat=False))
        self.assertRaises(AssertionError,B.parse,'AH')
        self.assertRaises(AssertionError,B.parse,'HAL')
        self.assertRaises(AssertionError,B.parse,'AUXXX')
    def test_replay_order(self):
        job=[dict(id='sample',arm='ask')]
        x=dict(slot=1,id='sample',arm='ask')
        self.assertEqual(L.index([x],job)[1],x)
        self.assertRaises(AssertionError,L.index,[x,x],job)
        self.assertRaises(AssertionError,L.index,[dict(x,arm='hint')],job)
        self.assertRaises(AssertionError,L.index,[dict(x,slot=0)],job)
if __name__=='__main__':unittest.main()
