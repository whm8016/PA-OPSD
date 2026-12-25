"""Arithmetic consistency of a declared relationship. Independent of learner, rating and proposed help."""
from .structure import FORM,arithmetic
from fractions import Fraction
import re
def require(ok,why):
    if not ok:raise ValueError(why)
def exact(a,b):
    require(b!=0,'zero_denominator')
    x=Fraction(a,b);require(x.denominator==1 and x>0,'not_positive_integer')
    return x.numerator
def literal(s,variables):
    require(type(s)==str and 0<len(s)<60 and re.fullmatch(r'[a-z0-9 ()+*-]+',s),'unsupported_expression')
    try:q=arithmetic(s,variables)
    except (TypeError,KeyError,ValueError,SyntaxError) as exc:raise ValueError('unsupported_expression') from exc
    require(type(q)==int and abs(q)<=10**8,'outside_range')
    return q
def solve(m):
    require(type(m)==dict,'no_structure')
    op=m['op'];require(op in FORM,'unsupported_relation')
    require(m['expression']==FORM[op],'wrong_formula')
    d={k:literal(v['expression'],{}) for k,v in m['givens'].items()}
    if op in ('D','S'):
        require(set(d)==set('gme') and d['m']>0 and d['g']>0,'bad_coefficients')
        s=-1 if op=='D' else 1
        b=exact(d['g']-d['e'],d['m']+s);l=d['m']*b+d['e']
        require(l>0 and l+s*b==d['g'],'wrong_total')
        if m['conversion']=='带余':require(0<=d['e']<b,'bad_remainder')
        result=dict(l=l,b=b)
    elif op=='A':
        require(set(d)==set('acrs') and min(d['a'],d['c'])>0,'bad_scheme')
        n=exact(d['s']-d['r'],d['a']-d['c'])
        t=d['a']*n+d['r']
        require(t>0 and t==d['c']*n+d['s'],'inconsistent_scheme')
        result=dict(n=n,t=t)
    elif op=='F':
        if set(d)==set('nkr'):
            result=dict(d=exact(d['n']-d['r'],d['k']))
        elif set(d)==set('dkr'):
            result=dict(n=d['d']*d['k']+d['r'])
        elif set(d)==set('dk') and m['conversion']=='最大余数':
            result=dict(r=d['d']-1,n=d['d']*d['k']+d['d']-1)
        elif set(d)==set('kr') and m['conversion']=='最小除数':
            result=dict(d=d['r']+1,n=(d['r']+1)*d['k']+d['r'])
        else:raise ValueError('unknown_division_target')
        q=d|result
        require(q['n']==q['d']*q['k']+q['r'] and 0<=q['r']<q['d'] and q['k']>0,'bad_remainder')
    elif op=='G':
        require(set(d)==set('ac') and d['a']>=0,'bad_age')
        gap=exact(d['c']-d['a'],3)
        b=d['a']+gap;l=d['c']-gap
        require(l-b==b-d['a']==d['c']-l,'wrong_age_difference')
        result=dict(b=b,l=l)
    else:raise ValueError('unsupported_relation')
    answers=[literal(v['expression'],d|result) for v in m['sought']]
    require(answers and min(answers)>0,'unknown_answer')
    return dict(op=op,givens=d,solution=result,answers=answers)
