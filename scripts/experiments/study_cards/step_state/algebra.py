"""Auditable affine question annotation. Numeric solutions never feed the estimator."""
from collections import Counter
from fractions import Fraction
import re
from .io import rows,lines,write,sha,use
from . import DIR

TAGS=set('和差倍问题 盈亏问题 年龄问题 除法中四量关系 倍数问题 移多补少 和差倍应用题 两量还原问题 带余除法 倍数问题应用题'.split())
REASONS=dict(mult="多轮非单步还原",other="超出本模型",image="图示依赖",bound="需离散边界或取余",constant="不变量或直接乘算",symbolic="符号推理或结构判断",multi="多道独立小问",conflict="题面夹带可疑算式")
REL=dict(S="和",D="差",V="逆推一量",F="正向代入",E="等量比较")
def expression(s,m,b,n,c):
    if s=='A':return m,b
    if s=='B':return n,c
    a,d=re.fullmatch(r'([+-]?\d*)x([+-]\d+)?',s).groups()
    return (-1 if a=='-' else 1 if not a else int(a)),int(d or '0')

def display(m,b):
    if not m:return str(b)
    x='x' if m==1 else '-x' if m==-1 else f'{m}x'
    return x+(f'{b:+}' if b else '')

def form(kind,m,b,n,c,t):
    a=display(m,b);w=display(n,c)
    return dict(V=a+'='+str(t),F=f'x={t}, A={a}',E=f'{a}={w}',
          S=f'({a})+({w})={t}',D=f'({a})−({w})={t}')[kind]

def sign(x):return '0' if not x else ('+' if x>0 else '-')

def parse(data):
    q,kind,*cols=data.split()
    if not cols:return dict(q=q,skip=REASONS[kind],active=False)
    m,b,n,c,t,expected=map(int,cols[:6])
    goals=cols[6].split(',')
    flags=sorted(cols[7:])
    assert kind in REL and ((kind not in ('F','V')) or not (n or c))
    assert kind!='E' or not t
    op=1 if kind=='S' else -1
    coef,rhs=(m+op*n,t-b-op*c) if kind!='F' else (1,t)
    x=Fraction(rhs,coef)
    assert x.denominator==1 and x==expected and x>0,(q,x)
    x=int(x); A=m*x+b;B=n*x+c
    assert {'S':A+B,'D':A-B,'V':A,'F':x,'E':A-B}[kind]==t
    if 'divrem' in flags:assert 0<b<x
    if 'div' in flags:assert not b
    goals=[expression(g,m,b,n,c) for g in goals]
    values=[a*x+d for a,d in goals]
    assert min(values)>0
    # Coarse action at the end of this solution. Exact choices of coefficients are not input features.
    action='many' if len(goals)>1 else ('base' if goals[0]==(1,0) else 'derived')
    rel=kind
    if kind=='E' and 'place' in flags:rel='place'
    elif kind=='E' and ('branch' in flags or 'rate' in flags):rel='comparison'
    elif kind=='E':rel='allocation'
    gap='plain'
    if rel=='allocation':
        gap='exact' if not b*c else ('mixed' if b*c<0 else 'both+' if b>0 else 'both-')
    elif 'internal' in flags:gap='conserve' if kind=='S' else 'two_ends'
    elif 'external' in flags:gap='outside'
    elif 'shift' in flags:gap='time'
    elif 'divrem' in flags:gap='remainder'
    elif 'div' in flags:gap='quotient'
    elif b or c:gap='offset'+sign(b+op*c)
    elif 'chain' in flags or 'group' in flags:gap='compose'
    elif 'scale' in flags:gap='rescale'
    kc={'op:'+rel,'target:'+action,'change:'+gap}
    if kind in ('V','S','D') and abs(m)>1:kc.add('ratio')
    if 'div' in flags or 'divrem' in flags:kc.add('division')
    if kind!='F' and abs(coef)>1:kc.add('solve_unit')
    if kind!='F' and rhs!=t:kc.add('adjust:'+sign(rhs-t))
    kc.update('ctx:'+s for s in flags if s!='partial')
    return dict(q=q,active=True,kind=kind,coefficients=[m,b,n,c,t],equation=form(kind,m,b,n,c,t),base=x,
        A=A,B=B,goals=[display(*g) for g in goals],values=values,flags=flags,kc=sorted(kc),
        operation=rel,goal=action,condition=gap,partial='partial' in flags)

def tables():
    cats=[]
    for name in ['equations','context']:
        table={}
        for r in (DIR/(name+'.tsv')).read_text('utf8').splitlines():
            item=parse(r)
            assert item['q'] not in table
            table[item['q']]=item
        cats.append(table)
    assert not set(cats[0])&set(cats[1])
    return cats

def run(out):
    people=rows(use('inventory01','samples.jsonl'))
    cur={p['current'] for p in people}
    it={x['q']:x for x in rows(use('inventory01','items.jsonl'))}
    subset={q for q,x in it.items() if ('倍' in x['body'] or TAGS.intersection(x['tags'])) and (x['n']>=10 or q in cur)}
    tab,extra=tables()
    assert set(tab)==subset and len(tab)==325
    full=rows(use('inventory01','events.jsonl'))
    check={q:v for q,v in tab.items() if v['active']}
    divergent=[q for q,v in check.items() if v['operation']=='allocation' and '盈亏' not in str(it[q]['tags'])]
    # Coarse or noisy supplied tags are a comparator, not ground truth for our mathematical relation.
    assert set(divergent)=={'643','1482','1487','1923'}
    lines(out/'tag_disagreements.jsonl',[dict(**check[q],body=it[q]['body'],labels=it[q]['tags']) for q in divergent])
    cases=[dict(**item,body=it[q]['body'],n=it[q]['n'],label=it[q]['tags'],aux=q in extra)
           for q,item in (tab|extra).items()]
    lines(out/'samples.jsonl',cases)
    lines(out/'qmatrix.jsonl',[dict(q=q,**{k:r[k] for k in ('operation','condition','goal','kc')}) for q,r in check.items()])
    info=dict(checked=len(tab),coded=len(check),excluded=Counter(v['skip'] for v in tab.values() if not v['active']),
         groups=Counter(r['operation'] for r in check.values()),conditions=Counter(r['condition'] for r in check.values()),
         partial=sum(r['partial'] for r in check.values()),total_runs=sum(it[q]['n'] for q in check),
         current=sum(e['current'] in check for e in people),extra=len(extra))
    for k,g in [('panel',True),('wide',False)]:
        e=[s for s in full if s['first'] and s['t'][:7] in ['2021-0'+str(i) for i in range(1,6)]
                         and (not g or s['prior_index']!=None) and s['q'] in check]
        info[k]=dict(n=len(e),people=len(set(s['u'] for s in e)),items=len(set(s['q'] for s in e)),
             clusters=len(set(it[s['q']]['cluster'] for s in e)),goals=Counter(check[s['q']]['goal'] for s in e))
    print(info)
    write(out/'checks.json',info)
