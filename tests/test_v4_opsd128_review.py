"""No traffic. Validate the joins between masked review, training and first answers."""
from pathlib import Path
from collections import Counter
import unittest
import hashlib

from scripts.experiments.v4_opsd128 import wording, prefix_evidence as evidence
from scripts.experiments.v4_opsd128.train import read,rows,sha
from scripts.experiments.v4_opsd128.route_compose import number

ROOT=Path('outputs/pa_opsd/v4_opsd128_20261224_r1')


class Review(unittest.TestCase):
    def test_not_denoting_history_error(self):
        flags=wording.scan('小同学，之前那道题你答对了。')
        self.assertEqual([k for k,v in flags.items() if v],['greeting','previous','right'])
        self.assertEqual(wording.scan('小同学！')['only_greeting'],1)
        self.assertEqual(wording.scan('小同学，先看这道题。小同学。')['repeated'],1)
        self.assertEqual(wording.scan('刚才和刚刚')['recent'],1)
        for text in ['题号是3','题42','第12题','[2418]','【 23 】','question_42-image_1']:
            self.assertEqual(wording.scan(text)['number'],1)

    def test_literal_result_phrases(self):
        for prefix in '做答算':
            self.assertEqual(wording.scan(prefix+'对了')['right'],1)
            self.assertEqual(wording.scan(prefix+'错了')['wrong'],1)
        for text in ['大宽看错十位上的数','检查对应的底和高','你做得很好']:
            self.assertEqual(wording.scan(text)['right']+wording.scan(text)['wrong'],0)

    def test_shared_prefix_first_actual_token(self):
        from scripts.experiments.v4_opsd128.same_event import unmatched
        self.assertEqual(unmatched([1,2,32664,34187],[1,2,106670]),(2,[32664],[106670]))
        self.assertEqual(unmatched([1],[1,2]),(1,[],[2]))
        self.assertEqual(unmatched([1],[1]),(1,[],[]))

    def test_low_rank_distance_matches_dense(self):
        import numpy as np
        from scripts.experiments.v4_opsd128.weight_check import distance
        rng=np.random.default_rng(42)
        a,b=rng.normal(size=(8,53)),rng.normal(size=(21,8))
        self.assertEqual(distance(a,b,a,b),0.)
        for amount in (1e-6,.3):
            c,d=a+rng.normal(size=a.shape)*amount,b+rng.normal(size=b.shape)*amount
            self.assertAlmostEqual(distance(a,b,c,d),np.linalg.norm(2*(b@a-d@c)),places=12)

    def test_display(self):
        self.assertEqual(number(2.8375),'2.838')
        self.assertEqual(number(-.04525,4,True),'−0.0453')

    @unittest.skipUnless((ROOT/'claimsSAE01/verified.json').exists(),'Requires first stage files')
    def test_first_check(self):
        d=ROOT/'claimsSAE01'
        meta=read(d/'verified.json')
        self.assertEqual(meta['records'],sha(d/'records.json'))
        all_rows=read(d/'records.json')
        self.assertEqual(len({(x['i'],x['arm']) for x in all_rows}),420)
        by_key={(x['i'],x['arm']):x for x in rows(ROOT/'qualitySAE01/data.jsonl')}
        for g in 'SAE':
            selected=[x for x in all_rows if x['arm']==g]
            self.assertEqual(len(selected),140)
            self.assertEqual(Counter(x['decision'] for x in selected),Counter(meta['group'][g]))
            for x in selected:
                y=by_key[x['i'],x['arm']]
                self.assertEqual(x['raw'],hashlib.sha256(y['text'].encode()).hexdigest())
                if x['decision']=='W':
                    self.assertIn(x['quote'],x['text'])
                    self.assertTrue(x['history'][int(x['position'])-1].endswith('错误'))
                    self.assertEqual(y['history'],'E')

    @unittest.skipUnless((ROOT/'prefixMap01/verified.json').exists(),'Requires archived E training trajectory')
    def test_training_links(self):
        path=ROOT/'prefixMap01/alignment.json'
        meta=read(path.parent/'verified.json')
        self.assertEqual(sha(path),meta['data'])
        self.assertEqual(meta['source'],evidence.TRAJECTORY)
        links=read(path)
        self.assertEqual([x['i'] for x in links],list(range(1,129)))
        self.assertEqual({x['i'] for x in links if x['order']=='先提题'},evidence.NAMED)
        self.assertEqual(links[105]['position'],35)
        for x in links:
            if x['label']!='N':
                self.assertIsNotNone(x['position'])
                self.assertEqual(x['left'][-1],x['target'][0])
                self.assertTrue(all(t in x['reply'] for t in x['quotes']))
                position=x['reply'].index(x['target'])
                for quote in x['quotes']:
                    self.assertLessEqual(x['reply'].index(quote),position)
                    self.assertIn(x['target'],quote)


if __name__=='__main__':
    unittest.main()
