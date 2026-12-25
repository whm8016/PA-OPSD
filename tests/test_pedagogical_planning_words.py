"""Method checks for the local application, fixed-word decisions and scalar associations."""
from fractions import Fraction
import unittest
from scripts.experiments.pedagogical_planning import phrases as W, order_sensitivity as P
from scripts.experiments.pedagogical_planning.phrase_check import rank,score
from scripts.experiments.pedagogical_planning.phrase_report import contrast
from scripts.experiments.pedagogical_planning.panels import encode
from scripts.experiments.pedagogical_planning.common import NEW,TOKENIZER
from scripts.experiments.pedagogical_planning.compose_live import screened,ticket

class TestWords(unittest.TestCase):
    def test_spelling_on_same_positions(self):
        for task,keys in W.SLOTS.items():
            x,_,seq=W.variants(task,'base')
            for kind in W.VIEWS:
                y,_,order=W.variants(task,kind)
                self.assertEqual(set(keys),set(order))
                self.assertEqual(order==seq,kind!='order')
                for k in keys:
                    self.assertEqual(x[k]['long']==y[k]['long'],kind!='words')
                    self.assertEqual(x[k]['short']==y[k]['short'],kind!='swap' or k not in keys[:2])
    @unittest.skipUnless(TOKENIZER.exists(),'needs exact tokenizer')
    def test_equal_tokens(self):
        for task in W.SLOTS:
            for v in W.VIEWS:
                m,o,_=W.prompt('题目',task,'参考值',v)
                jobs={};ids,pairs=W.tasks_for(m,o,task,jobs)
                self.assertEqual(len(jobs),4)
                for form in ['long','short']:
                    tok=[encode(item[form]) for item in o.values()]
                    self.assertEqual(len({len(s) for s in tok}),1)
                    for _,k in pairs[form]:
                        self.assertEqual(jobs[k]['ids'],ids)
                        self.assertTrue(all(row[-1]==151645 for row in jobs[k]['alternatives']))
    def test_conditional_and_eos(self):
        self.assertEqual(rank({'A':-3.,'H':-3.})['winner'],'?')
        self.assertTrue(rank({'A':-3.,'H':-3.25})['near'])
        self.assertEqual(rank({'A':-3.,'H':-6.})['winner'],'A')
        a=dict(ids=[6,7],alternatives=[[1,1773,151645],[2,1773,151645]])
        b=dict(ids=[6,7],tokens=a['alternatives'],first=0,first_logits=[2.,1.],start_logit=1,last_logit=3,
               logp=[[-.5,-.5,-4.],[-1.5,-.5,-.25]])
        p,q=score({'length':2},a,b)
        self.assertLess(sum(p),sum(q));self.assertGreater(sum(p[:-1]),sum(q[:-1]))
        for bad in (dict(start_logit=0),dict(last_logit=4),dict(logp=[[0,0,0],[0,0,0]])):
            self.assertRaises(AssertionError,score,{'length':2},a,dict(b,**bad))
    def test_tie_is_no_correct_transition(self):
        g=dict(u=1,q='q',which='help',ids='one',short=rank({'H':-1.,'A':-1.}))
        y=dict(g,short=rank({'H':-3.,'A':-1.}))
        c=contrast([(g,y)],'short')
        self.assertEqual((c['changed'],c['strict_flip'],c['clear_changed']),(1,0,0))
    def test_age_whitelist_is_exact(self):
        line='从过去到现在、从现在到将来，各经过一段年龄差。'
        f={'age_steps':{'HCXNF':ticket(line)}}
        self.assertEqual(screened(f,'HCKPF',line),('keep',True))
        for s in [line+'你做对了。',line+'你已经知道了。','过去看过这题。']:
            self.assertEqual(screened(f,'HCKPF',s),('historical_or_personal',False))
        self.assertEqual(screened(f,'ACXNF',line),('historical_or_personal',False))
    def test_student_pairs_are_not_questions(self):
        def row(u,x,a,b):
            return dict(u=u,score={'own':x},values={'ask':{'overall_score':a},'hint':{'overall_score':b}})
        g=[row(1,.1,5,3),row(2,.9,1,3),row(3,.1,4,3)]
        self.assertEqual(P.per_question(g),[(Fraction(-2,3),0,1,2)])
        g[0]['values']['ask']=None
        self.assertEqual(len(P.per_question(g)),5)
        q=[dict(n=2,pairs=1,min=Fraction(1),max=Fraction(1)),dict(n=5,pairs=10,min=Fraction(-1),max=Fraction(-1))]
        s=P.summarize(q)
        self.assertEqual(s['question']['limits'],[0,0])
        self.assertEqual(s['pair']['exact'],['-9/11','-9/11'])
    @unittest.skipUnless((NEW/'latest01/verified.json').exists(),'needs versioned facts')
    def test_actual_hidden_result_changes_only_one_position(self):
        from scripts.experiments.pedagogical_planning.events import key
        cards=[W.binder().offer(*key(x)).cards for x in W.group('train','latest01')]
        self.assertEqual(sorted(e.correct for m in cards for _,e in m),[0,1])
        for m in cards:
            for _,e in m:
                opp=encode(W.card_text(e,True));open_=encode(W.card_text(e))
                self.assertEqual(sum(a!=b for a,b in zip(opp,open_,strict=True)),1)
