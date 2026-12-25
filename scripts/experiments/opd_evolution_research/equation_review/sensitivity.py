"""After-the-fact mechanism checks. Retain the original denominators and labels."""
from .common import *
from .equation import clean,parse
from .stats import delta
def strict(t,z):
    if not z['correct']:return False
    def scale(s):
        (a,_),(b,_)=parse(s)
        return abs(a-b)
    return scale(z['raw'])==scale(t['reference'])
def adjudicate(q,s,ok):
    # Applies to the specific observed strings only. Same treatment regardless of source arm.
    text=''.join(s.split())
    if q=='1916' and text=='3x-3+6x=51':return False
    if q=='2621' and text=='(x-4+8)+(x+4-8)+(x)=96':return False
    if q=='1336' and text in ('x-8+4=2(x-8)','x-8+4=(x-8)*2/1'):return False
    if q=='1291' and text=='(9*x+40)/(12*x+10)=1':return True
    return ok
def run(out,check):
    d=rows(use(check,'samples.jsonl'))
    case=[];stats={}
    for r in d:
        for view,z in {'draft':r['draft'],**r['results']}.items():
            if z['correct']!=adjudicate(r['q'],z['raw'],z['correct']) or z['correct']!=strict(r,z):
                case.append(dict(i=r['i'],q=r['q'],view=view,random=r['stochastic'],ref=r['reference'],candidate=z['raw'],
                    primary=z['correct'],slope=strict(r,z),manual=adjudicate(r['q'],z['raw'],z['correct'])))
    lines(out/'samples.jsonl',case)
    for code in ['same_slope','annotated']:
        def score(r,k):
            z=r['draft'] if k=='draft' else r['results'][k]
            return strict(r,z) if code=='same_slope' else adjudicate(r['q'],z['raw'],z['correct'])
        w={v:sum(score(t,v) for t in d) for v in ['P','N','W','M','draft']}
        stats[code]=dict(n=len(d),totals=w,vs_public=delta(d,lambda t:score(t,'M'),lambda t:score(t,'P')),
                 vs_draft=delta(d,lambda t:score(t,'M'),lambda t:score(t,'draft')))
    print(stats);write(out/'stats.json',stats)
