"""Train-side integrity of evidence binding, public inputs, typed prefixes and teacher controls."""
import unittest
from copy import deepcopy
from scripts.experiments.pedagogical_planning import binding as B, render as P, panels as S, turns as T
from scripts.experiments.pedagogical_planning.math_cards import CASES,check,neutral,tail
from scripts.experiments.pedagogical_planning.common import NEW,HERE,read,public_ids
class Harness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (NEW/'validate01/status.json').exists():raise unittest.SkipTest('requires locked study inputs')
        cls.group=S.sample('train','validate01')
        cls.person=next(t for t in cls.group if len(t['candidates'])==2)
    def test_link_order_and_identity(self):
        x=self.person
        for arm in ('own','alias','reverse'):
            c=B.candidates(x,arm)
            for code,q in c:
                e=q['event']
                purpose='P' if e['y']==1 else 'R'
                ticket=B.request_id(x,arm)
                link=B.decision(x,arm,'AC'+code+purpose+'S',ticket)
                self.assertEqual(link['event'],e)
                self.assertIn(e['t'].replace('T',' '),link['fact'])
                self.assertIn('['+e['q']+']',link['fact'])
                self.assertEqual('答错' in link['fact'],not e['y'])
                self.assertFalse(B.decision(x,arm,'AC'+code+('R' if e['y'] else 'P')+'S',ticket)['fact'])
        self.assertRaises(ValueError,B.decision,x,'none','ACXNS',B.request_id(x,'own'))
        self.assertRaises(ValueError,B.decision,self.group[-1] if x is not self.group[-1] else self.group[0],'own','ACXNS',B.request_id(x,'own'))
    def test_tampered(self):
        t=deepcopy(self.person);t['candidates'][0]['event']['y']^=1
        self.assertRaises(ValueError,B.candidates,t,'own')
        t=deepcopy(self.person);t['score']['total']+=.125
        self.assertRaises(ValueError,P.reconstruction,t,'own','ACXNS',B.request_id(t,'own'),'你怎么看？',True)
    def test_no_card_and_screen(self):
        t=self.person;k=B.request_id(t,'none')
        self.assertEqual(B.decision(t,'none','ACXNS',k)['status'],'declined')
        for plan in ['ACKPS','ACVRS','ACVNS','ACXRS']:
            z=P.reconstruction(t,'none',plan,k,'先想一想？',True)
            self.assertEqual(z['guide'],'')
            self.assertTrue(z['blocked_reference'])
            self.assertEqual(z['display'],'先想一想？')
        self.assertRaises(ValueError,P.reconstruction,t,'none','ABC',k,'a',True)
        self.assertIsNone(P.reconstruction(t,'none','ACXNS',k,'你上次答对了[123]。',True)['display'])
        self.assertIsNone(P.reconstruction(t,'none','ACXNS',k,'你怎么看？',False)['display'])
        # The screen is intentionally not a math grader.
        self.assertEqual(B.fence('一加一等于三。',True),'keep')
    def test_turn_prefixes(self):
        for t in self.group:
            for condition in B.NAMES:
                z=S.panel_arm(t,condition)
                m,follow=T.to_turn(z)
                for j,q in enumerate(follow):
                    before=public_ids(S.encoder(),m)
                    for alt,token in zip(z['letters'][j],z['options'][j]):
                        step=m+[dict(role='assistant',content=alt),dict(role='user',content=q)]
                        self.assertEqual(public_ids(S.encoder(),step)[:len(before)+1],before+[token])
                    m=step
    def test_role_separation(self):
        for t in self.group:
            stem=B.messages(t,'own');math=B.math_input(t,'AOKPS')
            self.assertEqual(math,B.math_input(t,'AOVRS'))
            self.assertEqual(math,B.math_input(t,'AOXNS'))
            self.assertNotIn(t['sample_id'],str(stem))
            self.assertNotIn('总体参考值',str(math))
            self.assertNotIn('局部参考值',str(math))
            self.assertNotIn(CASES[t['q']][-1],str(stem)+str(math))
            self.assertNotIn(CASES[t['q']][1],str(stem)+str(math))
            for item in t['candidates']:
                old=item['event']
                self.assertNotIn(old['t'],str(stem))
                self.assertNotIn(B.bank()[old['q']]['body'],str(math))
                self.assertNotIn('['+old['q']+']',str(math))
    def test_checked_training_math(self):
        for q in {t['q'] for t in self.group}:
            z=check(q)
            self.assertEqual(len(S.encode(neutral(z['role'],z['clue']))),len(S.encode(tail(z['role'],z['clue']))))
            self.assertTrue(z['ok'])
    def test_domain_and_tie(self):
        rows=[line.split('\t') for line in read(HERE/'relationships.tsv').splitlines()]
        self.assertEqual({v[0] for v in rows},set().union(*B.CHECKED.values()))
        self.assertTrue(T.changed([2,3,3.125],[2,3.125,3])['near'])
        self.assertTrue(T.changed([2,3,3.125],[2,3.125,3])['flip'])
        self.assertRaises(AssertionError,T.changed,[1,3],[1,5])
