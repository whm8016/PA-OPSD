import unittest
import json


def read(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]


from scripts.experiments.study_cards.evidence_gate.sensitivity import (
    BASE, effect, review, verify
)
from scripts.experiments.study_cards.harness.cross_scores import KEYS


def score(v):
    return dict.fromkeys(KEYS, v) if v is not None else None


class TestGateStats(unittest.TestCase):
    def test_correlated_missing(self):
        rows = [dict(qid=q, scores=dict(p=score(p), b=score(b)),
                     source=dict(p=src, b='b'))
                for q,p,b,src in [('A',5,1,'p'),('A',2,2,'p'),('B',None,None,'b'),('C',None,3,'p')]]
        v=effect(rows,{'p':1,'b':-1})
        self.assertEqual(v['bounds'],[.5,1.5])
        self.assertEqual(v['equal'],[0,4/3])
        self.assertEqual(v['leave_one'],[-1.,2.])
        self.assertEqual((v['win'],v['tie'],v['loss'],v['missing']),(1,1,0,2))

    def test_annotated_texts(self):
        self.assertEqual(verify(BASE/'math_labels01')['api'],0)
        gold=read(BASE/'math_labels01/rows.jsonl')
        raw=read(BASE/'audit_full01/paired.jsonl')
        mock=[dict(qid=x['q'],scores={}) for x in raw]
        for t in gold:
            mock[t['number']-1]['scores'][t['arm']]=score(4 if t['code']=='P' else 1)
        small=review(mock,raw,gold)
        self.assertGreater(small['n'],0)
        for key in ['mean','overall']:
            self.assertEqual(small['scores'][key]['bounds'],[3.,3.])
            self.assertEqual(small['scores'][key]['win'],small['n'])
        for t in gold:
            mock[t['number']-1]['scores'][t['arm']]=None
        self.assertEqual(review(mock,raw,gold)['scores']['mean']['bounds'],[-4.,4.])
        self.assertEqual(verify(BASE/'labels01')['api'],0)
        self.assertEqual(len(read(BASE/'labels01/rows.jsonl')),128)

if __name__=='__main__':
    unittest.main()
