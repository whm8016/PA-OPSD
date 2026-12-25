import unittest,copy
from scripts.experiments.minimal420 import *
from scripts.experiments.minimal420.ic import jobs,check,MODEL
from scripts.experiments.minimal420.supplement import add_card
from scripts.experiments.minimal420.freeze import history

class TestMinimal(unittest.TestCase):
    def test_preserve(self):
        patches=edits()
        for v,r in zip(V,rows(D/'freeze03/candidate.jsonl'),strict=True):
            i=v['i'];x=patches[i]
            self.assertEqual(r,dict(S[i-1],content=x['content']))
            self.assertEqual([z['id'] for z in history(v,x)],x['refs'])
            self.assertEqual(''.join(parts(S[i-1]['content'])),S[i-1]['content'])
        self.assertEqual(sha(D/'freeze03/panel.jsonl'),sha(D/'freeze01/panel.jsonl'))
        self.assertRaises(AssertionError,expand,4,'〈2〉')
        self.assertRaises(AssertionError,expand,4,'〈42〉')
        self.assertRaises(ValueError,history,V[366],dict(refs=['420'],content=''))
    def test_strict(self):
        v=list(rows(D/'card03/added.jsonl'))
        self.assertEqual(len(v),15)
        self.assertTrue(all(r['id'] not in FIT for r in v))
        for t in v:
            a=t['i']-1
            now=V[a]['question'];s=S[a]['public'];past=t['event']['text']
            time_now=now.split('时间: ')[-1].splitlines()[0]
            tied=past.replace(t['proof']['time'],time_now)
            self.assertEqual(add_card(now,[tied],s),(s,None))
            self.assertEqual(add_card(now,[now],s),(s,None))
            before=copy.deepcopy(s)
            msg,new=add_card(now,[tied,past],s)
            self.assertEqual(s,before)
            self.assertEqual(new['pos'],2)
            self.assertEqual(new['text'],past)
            self.assertIn(past.splitlines()[0],msg[1]['content'])
            self.assertNotIn(past.splitlines()[0],s[1]['content'])
            if not new['correct']:
                self.assertEqual(t['i'],240)
                self.assertNotRegex(t['content'],'做对|答对')
    def test_independent_questions(self):
        b=list(jobs())
        self.assertEqual(64,len(b))
        self.assertEqual({(r['id'],arm) for arm in ['raw','v1','v2'] for r in S if r['id'] in FIT},
                         {(r['id'],r['arm']) for x in b for r in x['items'].values()})
        for x in b:
            self.assertEqual(len({v['q'] for v in x['items'].values()}),6)
            self.assertNotIn('"arm"',x['messages'][1]['content'])
        self.assertRaises(AssertionError,check,dict(model=MODEL,choices=[dict(finish_reason='stop',message=dict(content='{}'))]))
    def test_same_answer_example(self):
        for i in (248,251):
            r=edits()[i]
            self.assertNotIn('120',r['content'])
            self.assertIn('70',r['content'])
if __name__=='__main__':unittest.main()
