"""Compare mathematical starts separately from fixed greetings and evidence."""
import copy
import unittest
from scripts.experiments.pedagogical_planning import fresh
from scripts.experiments.pedagogical_planning.focus_audit import strip_intro
from scripts.experiments.pedagogical_planning.focus_writer import FocusWriter,focus,printed
from scripts.experiments.pedagogical_planning.focus_results import compare
from scripts.experiments.pedagogical_planning.step_writer import INTRO,GENERAL,make
from scripts.experiments.pedagogical_planning.release_binding import LATEST,STATIC,ticket
from scripts.experiments.pedagogical_planning.binding import fence

class TestComparison(unittest.TestCase):
    def test_greeting_does_not_count_as_mathematics(self):
        data=[dict(u=1,q='x',plan='H'+f+'XNF',condition=c,prefix='',prior=INTRO[f]+'一个问题？',current=v)
              for f,c,v in [('O','own','指的是谁？'),('L','other','怎么算？')]]
        m=compare(data,'own','other')
        self.assertEqual((m['prior_wording'],m['prior_stripped'],m['current_stripped'],m['only_start']),(1,0,1,1))
        self.assertEqual(m['changed_help'],0)
    def test_prefix_only(self):
        data=[dict(u=1,q='x',plan='HCXNF',condition=c,prefix=s,prior='问题？',current='问题？')
              for c,s in [('own','提示。'),('other','')]]
        m=compare(data,'own','other')
        self.assertEqual((m['prior_complete'],m['current_stripped'],m['changed_teaching_plan']),(1,0,0))
    def test_arithmetic_print(self):
        self.assertEqual(printed('30-6+3*2'),'30－6＋3×2')
        for expr in ('2//3','2**7','a+1','1，2','2*3=6'):
            with self.assertRaises(ValueError):printed(expr)

@unittest.skipUnless((fresh.HOME/'manifest.json').is_file(),'needs read-only state release')
class TestFocus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _,cls.store=fresh.package()
    def item(self,q):
        return self.store.get_item(q)['math']
    def test_divisor_three_starts(self):
        m=self.item('2287')
        a=focus(m,'H','O','F');b=focus(m,'H','C','F');c=make(m,'H','L','F')
        self.assertIn('137÷□',a);self.assertIn('137－5',b);self.assertIn('除数乘商',c)
        self.assertEqual(len({strip_intro(x) for x in (a,b,c)}),3)
        self.assertNotIn('137－5',focus(m,'A','C','F'))
    def test_sum_of_two_or_four(self):
        self.assertIn('68－6－3',focus(self.item('2431'),'H','C','F'))
        self.assertNotIn('2019－49',focus(self.item('2288'),'H','C','F'))
    def test_transition_and_backtracking(self):
        self.assertIn('□－10',focus(self.item('1105'),'H','O','F'))
        self.assertIn('80＋10－6',focus(self.item('1105'),'H','C','F'))
        self.assertIn('□＋6',focus(self.item('2277'),'H','O','F'))
        self.assertIn('20＋20',focus(self.item('1106'),'H','C','F'))
    def test_age_check_does_not_weaken_history_filter(self):
        self.assertEqual(fence('能用题目中较早那次的描述，检查哪个符号代表小象今年的年龄吗？',True),'historical_or_personal')
        for q in ('2822','2999'):
            v=focus(self.item(q),'H','O','W')
            self.assertEqual(fence(v,True),'keep')
            self.assertEqual(fence(v+'你上次答对了。',True),'historical_or_personal')
    def test_second_item_lookup_cannot_change_the_text(self):
        src=self.store.get_item('2287');other=copy.deepcopy(src)
        other['math']['givens']['n']['expression']='999'
        class Changing:
            n=0
            def get_state(self,*a,**kwargs):return {'version':LATEST,'item_version':STATIC}
            def get_item(self,*a):
                self.n+=1
                return src if self.n==1 else other
        writer=FocusWriter(Changing(),{ticket(src)},version=LATEST)
        out=writer.write('u','2287','t','HCXNF')
        self.assertEqual(writer.store.n,2)
        self.assertEqual((out['reason'],out['text']),('not_reviewed',GENERAL))
