"""Offline endpoint safeguards. No API, training or remote launches."""
from pathlib import Path
import unittest
import os
import numpy as np
from scripts.experiments.v4_opsd128 import train
from scripts.experiments.v4_opsd128.quality import proportions
from scripts.experiments.v4_opsd128.analyze import compare,inputs,read,rows,sha,summary,V
from scripts.experiments.v4_opsd128.score import CAP
from scripts.experiments.v4_opsd128.ic import LIMIT
from scripts.experiments.v4_opsd128.probe import cases
from scripts.experiments.v4_opsd128.natural_probe import FIT

class Endpoints(unittest.TestCase):
    def setUp(self):
        self.root=Path('outputs/pa_opsd/v4_opsd128_20261224_r1')
    def test_bootstrap_sign(self):
        q=list('abcbba')
        x=np.asarray([3,4,4,5,4,5],dtype=float).reshape(-1,1)
        y=np.full_like(x,3)
        m=np.ones(6,dtype=bool)
        a,b=compare(x,y,q,m),compare(y,x,q,m)
        self.assertEqual((a['wins'],a['losses'],a['ties'],a['clusters']),(5,0,1,3))
        self.assertAlmostEqual(a['effect'][0],7/6)
        np.testing.assert_allclose(a['ci'],-np.asarray(b['ci'])[::-1])
    def test_separate_uncertainty(self):
        r=proportions([dict(history=h,math=m,direct=0) for h,m in [('N','K'),('S','U'),('U','E'),('E','E')]])
        self.assertEqual((r['references'],r['either'],r['math_error'],r['unsupported'],r['ambiguous']),(3,2,2,1,1))
    def test_missing_and_stops(self):
        x=np.asarray([[1]*6,[np.nan]*6])
        y=[dict(tokens=[1,151645],content='a'),dict(tokens=[1]*384,content='')]
        s=summary(x,y)
        self.assertEqual((s['n'],s['empty'],s['graded'],s['no_eos']),(2,1,1,1))
        self.assertTrue(all(v is None for v in s['mean']))
    def test_limits(self):
        self.assertLessEqual(CAP+LIMIT,1000)
    def test_128(self):
        m=self.root/'materials03'
        if not m.exists():self.skipTest('No local panel')
        self.assertEqual(sha(m/'fit.jsonl'),FIT)
        for arm in 'AB':
            self.assertEqual(train._inputs(m,arm,False),train._inputs(self.root/'public01',arm,False))
        fit=rows(m/'fit.jsonl')
        self.assertEqual(len(cases(fit,'B')),450)
        self.assertEqual(sum(x['teachers']['D']==x['public'] for x in fit),14)
        self.assertTrue(all(x['teachers']['C']!=x['public'] and x['teachers']['E']!=x['public'] for x in fit))
        self.assertEqual(sum(len(x['full']) for x in fit),21153)
        self.assertFalse(set(x['id'] for x in fit)&set(x['id'] for x in rows(m/'dev.jsonl')))
        self.assertEqual(sha(m/'dev.jsonl'),sha(V/'pack01/v4/dev.jsonl'))
    def test_offline_diagnosis(self):
        if not (V/'pack01/v4/dev.jsonl').exists():self.skipTest('No local panel')
        dev,g,q,diag=inputs()
        self.assertEqual((len(dev),len(set(q)),diag['correct'],diag['empty']),(140,92,111,0))
        self.assertEqual(sum(sum(v) for v in diag['matrix']),140)
if __name__=='__main__':unittest.main()
