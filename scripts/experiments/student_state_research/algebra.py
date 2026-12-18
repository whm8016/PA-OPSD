"""Independent arithmetic and symbolic checks on manually read, static word problems."""
from common import *
from collections import Counter
from fractions import Fraction as R
import ast,operator
import sympy as sy
NAMES={'A':'两方案同总量','D':'二量差倍','S':'二量和倍','T':'三量同基准求和','H':'二量和差','G':'年龄三段等距','M':'年龄两段等距',
       'W':'多人年龄和求间隔','P':'两个时点的年龄比例','F':'带余除法四量','K':'被除数与除数同比放大'}
CTX={
 '等额分发':'分物 饲喂 分工','容器配套':'装箱 配比','场所容量':'住宿 乘车 乘船 座位 运输',
 '速度工期':'进度 行程','长度测量':'测量 路程 长度','年龄':'年龄','抽象数':'纯数',
 '日常物品':'物品 食品 果品 图书 车辆','生物与收获':'动物 种植 采摘 捕捞 农产',
 '人员':'人数','体积质量':'体重 油量 水量 粮食','金额':'价格 钱款','其他':'能量 做题 几何'}
FINE={k:g for g,v in CTX.items() for k in v.split()}
MATH_OP={
 'A':'t = a·n + r = c·n + s', 'S':'l+b=g, l=m·b+e', 'D':'l−b=g, l=m·b+e',
 'H':'l+b=g, l−b=e','T':'b+l+h=g, l=m·b+e, h=j·b+f',
 'P':'l=m·b+e, l+v=j·(b+v)+f','G':'b−a=l−b=c−l','M':'m−a=c−m',
 'W':'c−a=u·w','F':'n=d·k+r, 0≤r<d, d>0','K':'n=d·q+s, z·n=(z·d)·k+r, 0≤r<z·d'}
OP={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}
def calc(expr,params=None):
    def visit(v):
        if isinstance(v,ast.Constant) and type(v.value)==int:return R(v.value)
        if isinstance(v,ast.Name) and params is not None:return params[v.id]
        if isinstance(v,ast.UnaryOp) and isinstance(v.op,ast.USub):return -visit(v.operand)
        if isinstance(v,ast.BinOp):return OP[type(v.op)](visit(v.left),visit(v.right))
        raise ValueError(expr)
    return visit(ast.parse(expr,mode='eval').body)

def unpack(row):
    q,op,ctx,*v=row
    if op=='X':return None
    goal,stage=v[-2:];v=v[:-2]
    def at(keys,z):
        return dict(zip(keys,z,strict=True))
    if op=='A':
        a,b,*z=v
        obj={'n':a,'t':b};params=at('arcs',z);unit={k:u.split('/')[1] for k,u in obj.items()}
        obj={k:u.split('/')[0] for k,u in obj.items()}
        names='第一方案每份量 第一方案有符号余额 第二方案每份量 第二方案有符号余额'
    if op in ('D','S','T','H','P','G'):
        roles='blh' if op=='T' else 'bl'
        obj=at(roles,v[:len(roles)])
        unit=dict.fromkeys(roles,v[len(roles)])
        keys,names={'T':('gmejf','合计 第一倍数 第一偏移 第二倍数 第二偏移'),
              'G':('ac','较小者过去年龄 较大者将来年龄'),
              'P':('mevjf','早期倍数 早期偏移 间隔 后期倍数 后期偏移'),
              'D':('gme','差 倍数 偏移'),'H':('gme','和 比较基数系数 差'),
              'S':('gme','和 倍数 偏移')}[op]
        params=at(keys,v[len(roles)+1:])
    if op in ('M','W'):
        role,measure,*z=v
        obj={'m':role} if op=='M' else {'w':role+'的间隔'}
        unit={'m':measure} if op=='M' else {'w':'年'}
        params=at('ac' if op=='M' else 'acu',z)
        names='早端年龄 晚端年龄' if op=='M' else '早期年龄和 晚期年龄和 人数'
    if op=='F':
        obj=at('ndkr',['被除数','除数','商','余数']);unit=dict.fromkeys(obj,'数')
        if stage=='读图等分':
            obj=at('ndkr',['花总数','花瓶数','每瓶数量','剩余花']);unit=at('ndkr',['枝','个','枝/瓶','枝'])
        if stage=='读图成组':
            obj=at('ndkr',['扣子总数','每件扣数','完整衣服件数','剩余扣子']);unit=at('ndkr',['个','个/件','件','个'])
        params=at('ndkr',v);names='被除数 除数 商 余数'
    if op=='K':
        obj={'k':'新商','r':'新余数'};unit=dict.fromkeys(obj,'数')
        params=at('qsz',v);names='原商 原余数 放大倍数'
    raw={k:x for k,x in params.items() if x!='?'}
    return dict(q=q,op=op,ctx=ctx,domain=FINE[ctx],goal=list(goal) if op=='A' else goal.split(','),stage=stage,unit=unit,obj=obj,
                param=raw,param_name=at(params,names.split()),full_param=params)

def solve(rec):
    op=rec['op'];stage=rec['stage']
    z={k:calc(s) for k,s in rec['param'].items()}
    if op=='A':
        a,r,c,s=[z[i] for i in 'arcs']
        assert a>0 and c>0 and a!=c
        n=(r-s)/(c-a);x={'n':n,'t':a*n+r}
        check=lambda w:[w['t']-a*w['n']-r,w['t']-c*w['n']-s]
    if op in ('S','D','T','H'):
        m,e,g=z['m'],z['e'],z['g']
        k=-1 if op=='D' else 1
        j=z.get('j',R(0));f=z.get('f',R(0))
        b=(g-e-f)/(m+k+j)
        x={'b':b,'l':b*m+e}
        if op=='T':x['h']=b*j+f
        def check(w):
            return [w['l']+k*w['b']+w.get('h',0)-g,w['l']-m*w['b']-e]+([w['h']-j*w['b']-f] if op=='T' else [])
        if op=='D':assert x['l']>b
        if op=='H':assert m==1 and e>0
        if stage in ['带余','带余缩放','带余倍链','整除商']:assert 0<=e<b
        if stage=='已知除数':assert 0<=e<m
    if op=='P':
        m,e,v,j,f=[z[i] for i in 'mevjf']
        b=(f-e+(j-1)*v)/(m-j);x={'b':b,'l':m*b+e}
        check=lambda w:[w['l']-m*w['b']-e,w['l']+v-j*(w['b']+v)-f]
    if op in ('G','M','W'):
        a,c=z['a'],z['c']
        assert c>a
        if op=='G':
            x={'b':a+(c-a)/3,'l':c-(c-a)/3}
            check=lambda w:[2*w['b']-a-w['l'],2*w['l']-c-w['b']]
        if op=='M':
            x={'m':(a+c)/2}
            check=lambda w:[2*w['m']-a-c]
        if op=='W':
            x={'w':(c-a)/z['u']}
            check=lambda w:[w['w']*z['u']-(c-a)]
    if op=='F':
        r=z.get('r');d=z.get('d');k=z.get('k');n=z.get('n')
        needed=next(iter(set('ndkr')-set(z))) if stage=='直接' else ''
        if stage=='最大余数':r=d-1
        if stage=='最小除数':d=r+1
        if stage.startswith('读图'):k,r=divmod(n,d);k=R(k)
        if needed=='d':d=(n-r)/k
        if n is None and k is not None:n=d*k+r
        x={key:v for key,v in zip('ndkr',[n,d,k,r]) if v is not None}
        assert 0<=r<d and d>0
        if k is not None:assert x['n']==d*k+r and k>0
        def check(w):
            eq=[w[key]-v for key,v in z.items()]
            if stage in ('最小除数','最大余数'):eq+=[w['r']-w['d']+1]
            if stage.startswith('读图'):eq+=[w['r']-n%d]
            if 'n' in w:eq+=[w['n']-w['d']*w['k']-w['r']]
            return eq
        # The integer-bound problem is separate from the equation check.
        if stage=='最大余数':
            assert r==max(range(int(d))) and (k is None or n==max(d*k+j for j in range(int(d))))
        if stage=='最小除数':
            assert d==min(h for h in range(1,int(d)+2) if h>r)
            assert n==min(h*k+r for h in range(1,int(d)+2) if h>r)
        if stage.startswith('读图'):assert d*k<=n<d*(k+1) and n%d==r
    if op=='K':
        q,s,z0=z['q'],z['s'],z['z']
        assert all(v>0 and v.denominator==1 for v in (q,s,z0))
        x={'k':q,'r':s*z0};check=lambda w:[w['k']-q,w['r']-s*z0]
        for d in range(int(s)+1,int(s)+100):
            assert divmod(z0*(q*d+s),z0*d)==(x['k'],x['r'])
    assert all(v.denominator==1 and v>=0 for v in x.values()),x
    assert all(v==0 for v in check(x))
    # Verify uniqueness independently. For F substitute givens before solving.
    free={name:sy.Symbol(name) for name in x if op!='F' or name not in z}
    eq=check({**(z if op=='F' else {}),**free})
    sol=sy.linsolve(eq,tuple(free.values()))
    assert len(sol)==1 and tuple(x[n] for n in free)==tuple(next(iter(sol))),(free,eq,sol,x)
    ans=[calc(g,x) for g in rec['goal']]
    assert all(w.denominator==1 and w>=0 for w in ans)
    return [int(w) for w in ans],{k:int(v) for k,v in x.items()}

def reads():
    for f in sorted(HERE.glob('reading_*.tsv')):
        for line in f.read_text('utf8').splitlines():
            if line.strip():yield f,line.split('\t')
def run(out):
    folder=source('shortlist01')
    check={z['q']:z for z in rows(folder/'samples.jsonl')}
    images=[ROOT/f'data/xes3g5m/official/XES3G5M/metadata/images/question_{q}-image_0.png' for q in [7428,7429]]
    sign(out,[folder/'samples.jsonl',*images,*sorted(HERE.glob('reading_*.tsv'))])
    checks=[];facts=[];issues=[];codes=Counter();audit=[];missing=[]
    for file,row in reads():
        q,op,ctx=row[:3];a=check[q]
        assert a['block']==int(file.stem.split('_')[1])
        codes[op]+=1
        if op=='X':
            facts.append(dict(q=q,op=None,reason=ctx));continue
        r=unpack(row);facts.append(r)
        try:
            values,x=solve(r)
            checks.append(dict(q=q,values=values,solved=x))
        except Exception as ex:
            print(q,str(ex));issues.append(dict(q=q,trace=traceback.format_exc()));continue
        stem=a['text'].split(" {'A':")[0]
        literals=set(int(n) for n in re.findall(r'\d+',stem))
        coded=set(int(n) for n in re.findall(r'\d+',' '.join([*r['param'].values(),*r['goal']])))
        unseen=coded-literals-{0,1,2}
        if unseen:missing.append(dict(q=q,diff=sorted(unseen)))
        if a['kind']=='单选':
            choices=ast.literal_eval("{'A':"+a['text'].split(" {'A':",1)[1]) if " {'A':" in a['text'] else {}
            options=[[int(v) for v in re.findall(r'\d+',v)] for v in choices.values()]
            # Named quantities can be ordered differently in the options.
            ok=any(sorted(u)==sorted(values) for u in options)
            if not ok:audit.append(dict(q=q,values=values,options=options))
    assert len(facts)==len(check)==len({r['q'] for r in facts}) and {r['q'] for r in facts}==set(check)
    lines(out/'samples.jsonl',facts);lines(out/'training_only.jsonl',checks)
    save(out/'summary.json',dict(codes=codes,n=len(facts),solved=len(checks),issues=issues,nonliteral=missing,choice_review=audit))
    print('readings',len(facts),'solved',len(checks),'issues',len(issues),'nonliteral',len(missing),'choice_check',len(audit))
