"""Controlled changes to one decision, exact ties, safe handling of arithmetic and unsupported claims."""
import unittest
from copy import deepcopy
from scripts.experiments.pedagogical_planning import parts, binding, choice_position as cp, step_arithmetic as sa
from scripts.experiments.pedagogical_planning.structure import FORM
from scripts.experiments.pedagogical_planning.spoken import achieved
from scripts.experiments.pedagogical_planning.mapping_analysis import align

class Controls(unittest.TestCase):
    def test_word_preference_can_cancel_without_obvious_semantic_win(self):
        x=dict(u=1,q='test',arm='own',turn=0,code=None,truth=None,previous='key',order='AHU',
               prior='HOXNS',collection='help',semantic='AHU',surface='H',mass=.9,
               logp={'A':-3.,'H':-1.,'U':-1.25})
        a=dict(x,variant='original',meaning='H',lexical='AHU')
        b=dict(x,variant='swap',meaning='A',lexical='HAU')
        z=align(a,b)
        self.assertEqual((z['stable'],z['tied'],z['competing'],z['residual'],z['shift']),(False,True,'U',0.,2.))
        self.assertRaises(AssertionError,align,a,dict(b,u=2))

    def test_help_symbol_and_order_are_distinct(self):
        m=[dict(content='system'),dict(content='A先问，H先给关系再问，U暂不判断先澄清。')]
        before=deepcopy(m)
        original,s0,x0,o0=cp.codes(m,None,0,'original',None)
        swap,s1,x1,o1=cp.codes(m,None,0,'swap',None)
        order,s2,x2,o2=cp.codes(m,None,0,'order',None)
        self.assertEqual(m,before);self.assertEqual(m,original)
        self.assertEqual([s[x.index('H')] for s,x in [(s0,x0),(s1,x1),(s2,x2)]],['H','A','H'])
        self.assertEqual([o.index('H') for o in [o0,o1,o2]],[1,1,0])
        self.assertIn('H先问',swap[1]['content']);self.assertTrue(order[1]['content'].startswith('H先给'))

    def test_use_cues_preserve_prefix(self):
        use='P借做对的旧题，R回顾错题，B只比较，N不引用。'
        m=[dict(content=s) for s in ['system',use,'K',use]]
        swap,s,x,o=cp.codes(m,1,3,'swap','K')
        self.assertTrue(all('P回顾错题' in swap[i]['content'] for i in (1,3)))
        self.assertEqual(s[x.index('R')],'P')
        for code,y,word in [('K',1,'“对”'),('K',0,'“错”'),('X',None,'没有选中')]:
            echo=cp.codes(m,y,3,'echo',code)[0];att=cp.codes(m,y,3,'attention',code)[0]
            self.assertEqual(echo[:-1],m[:-1]);self.assertEqual(att[:-1],m[:-1])
            self.assertIn(word,echo[-1]['content']);self.assertNotIn(word,att[-1]['content'])
            self.assertTrue(all(t[-1]['content'].endswith(use) for t in (echo,att)))

    def test_strict_transitions(self):
        rows=[dict(cluster=str(i//2),a=dict(margin=a),b=dict(margin=b)) for i,(a,b) in
              enumerate([(-1,1),(0,1),(1,0),(1,-1),(0,0),(-1,0)])]
        z=parts.transitions(rows,'a','b')
        self.assertEqual((z['repair'],z['harm'],z['ties']),(1,1,[2,3]))
        self.assertEqual(z['transition']['tie_to_positive'],1)
        self.assertEqual(z['transition']['positive_to_tie'],1)

    def test_formula_guards(self):
        def problem(op,target,**d):
            return dict(op=op,expression=FORM[op],conversion='',sought=[dict(expression=target)],
                        givens={k:dict(expression=str(v)) for k,v in d.items()})
        q=problem('F','d',n=137,k=22,r=5)
        self.assertEqual(sa.solve(q)['answers'],[6])
        self.assertRaises(ValueError,sa.solve,problem('F','n',d=5,k=22,r=5))
        self.assertRaises(ValueError,sa.solve,problem('F','d',n=138,k=22,r=5))
        self.assertRaises(ValueError,sa.solve,problem('A','n',a=1,c=1,r=-2,s=-10))
        self.assertEqual(sa.solve(problem('A','t',a=2,c=1,r=-10,s=-2))['answers'],[6])
        self.assertEqual(sa.solve(problem('S','l',g=50,m=1,e=10))['answers'],[30])
        self.assertEqual(sa.solve(problem('D','l',g=12,m=3,e=0))['answers'],[18])
        self.assertRaises(ValueError,sa.literal,'lambda: 7',{})
        self.assertRaises(ValueError,sa.literal,'z+1',{})

    def test_clarification_and_filter_limits(self):
        z=dict(plan='UOXNS',label=dict(clarify=False,action='N'))
        self.assertFalse(achieved(z));z['label']['clarify']=True;self.assertTrue(achieved(z))
        self.assertEqual(binding.fence('你把式子写成两步。',False),'truncated')
        self.assertEqual(binding.fence('你过去做对过。',True),'historical_or_personal')
        self.assertEqual(binding.fence('过去的年龄相差几岁？',True),'historical_or_personal')
        self.assertEqual(binding.fence('你已经发现这一步啦。',True),'keep')
