"""Human-checked static math at a fixed first instructional action, not a trained student model."""
import ast
from .common import *
from .panels import encoder,save_task,design,PRE,encode
from .binding import math_input
from .events import bank
from .state_release import package,DIGEST
CONTRACT=NEW/'题面结构补充.md'
TRAIN='245 419 1101 1118 2288 2822'.split()
ARMS=('plain','neutral','role','structure')
# Independently calculated from printed problem text. Never serialized to prompts or jobs.
REFERENCE={'245':[24//4],'419':[(10+5)//3],'1101':[32//4],'1118':[(17-1)//4],
 '2288':[2019-(2019-19)//50],'2822':[3+36//3,39-36//3],
 '1035':[12+12//2],'1063':[10-2,8-2],'1105':[(80+4)*3//4-10],'1106':[3*25,25],
 '1296':[6*7-10],'1337':[531-531//3],'1982':[100-120//3],'2119':[6*(21+3)],
 '2277':[6+12//2],'2287':[132//22],'2431':[68-9-(68-9-3)//7],'2999':[4+57//3],
 '3646':[40*3//4+5,40//4-2],'5697':[7*48//6]}
FORM={'S':'l+b=g, l=m·b+e','D':'l−b=g, l=m·b+e','G':'b−a=l−b=c−l',
      'A':'t = a·n + r = c·n + s','F':'n=d·k+r, 0≤r<d, d>0'}
def arithmetic(exp,scope):
    def val(x):
        if type(x)==ast.Name:return scope[x.id]
        if type(x)==ast.Constant and type(x.value)==int:return x.value
        if type(x)==ast.UnaryOp and type(x.op)==ast.USub:return -val(x.operand)
        if type(x)==ast.BinOp:
            op={ast.Add:int.__add__,ast.Sub:int.__sub__,ast.Mult:int.__mul__}[type(x.op)]
            return op(val(x.left),val(x.right))
        raise ValueError('outside simple arithmetic')
    return val(ast.parse(exp,mode='eval').body)
def inspect_math(q,m):
    op=m['op'];assert FORM[op]==m['expression']
    g={k:arithmetic(v['expression'],{}) for k,v in m['givens'].items()}
    sols=[]
    for a in range(1,2500):
        if op in ('S','D'):
            l=g['m']*a+g['e']
            if l+(a if op=='S' else -a)!=g['g']:continue
            z=dict(b=a,l=l)
        elif op=='G':
            l=a+(a-g['a'])
            if g['c']-l!=a-g['a'] or a<=g['a']:continue
            z=dict(b=a,l=l)
        elif op=='A':
            t=a*g['a']+g['r']
            if t!=a*g['c']+g['s'] or t<1:continue
            z=dict(t=t,n=a)
        elif op=='F':
            if a*g['k']+g['r']!=g['n'] or not 0<=g['r']<a:continue
            z=dict(d=a)
        sols.append([arithmetic(x['expression'],g|z) for x in m['sought']])
    assert sols==[REFERENCE[q]],(q,sols)
def config():
    return dict(**design('speech'),structure=sha(__file__),state_release=sha(HERE/'state_release.py'),
        manifest=DIGEST,protocol=sha(CONTRACT),review=sha(NEW/'正文复核补充.md'))
def group(split,gate):
    info=load(pin(gate,root=NEW));assert info['release']==DIGEST and info['program']==sha(HERE/'state_release.py')
    assert split in ['train','dev']
    base=[x for x in rows(pin(gate,'samples.jsonl',NEW)) if x['covered']]
    train=[min((x for x in base if x['split']=='train' and x['q']==q),
       key=lambda x:hashlib.sha256(('1218/'+x['sample_id']).encode()).hexdigest()) for q in TRAIN]
    dev=[x for x in base if x['split']=='dev']
    assert len(dev)==19 and len({x['q'] for x in dev})==14 and len(train)==6
    assert {x['q'] for x in dev+train}==set(REFERENCE)
    assert {bank()[x['q']]['cluster'] for x in dev}.isdisjoint(bank()[x['q']]['cluster'] for x in train)
    return train if split=='train' else dev
def memo(m):
    roles='对象：'+'、'.join(k+'指'+v+'（'+m['units'][k]+'）' for k,v in m['roles'].items())+'。'
    roles+='所求：'+'、'.join(x['role']+'（'+x['unit']+'）' for x in m['sought'])+'。'
    full=roles+'关系：'+m['relation']+'，'+m['expression']+'。'
    full+='条件：'+'，'.join(k+'='+v['expression']+'（'+v['role']+'）' for k,v in m['givens'].items())+'。'
    full+='目标：'+'、'.join(x['expression'] for x in m['sought'])+'。'
    return roles,full
# Pick a subsequence of complete non-specific sentences. No repeated fillers or extra numerical cues.
SENTENCES=('请仔细阅读题目。','先理解题意。','认真核对每句话。','注意题目的要求。','请组织好语言。',
           '表达应简明。','说法要准确。','注意措辞。','句子尽量读起来自然。','使用学生能听懂的说法。',
           '保持语气亲切。','提问要明确。','不偏离题意。','留出思考时间。','请检查表达是否通顺。',
           '问题要具体。','说话有条理。','避免冗长的解释。','请核对。','请简练。','请留意。')
def pad(base,n):
    p={0:''}
    for s in SENTENCES:
        for a,txt in list(p.items()):
            z=a+len(encode(s))
            if z<=n and z not in p:p[z]=txt+s
    assert n in p,n
    return base+p[n]
def prompts(x,plan,m):
    original=math_input(x,plan)
    role,full=memo(m)
    def add(s):
        u=original[-1]['content']
        d=u.split('\n从')
        assert len(d)==2
        w=d[0]+'\n备课用，请勿直接照抄。'+s+'\n从'+d[1]
        return [original[0],dict(role='user',content=w)]
    a=add(full);length=len(public_ids(encoder(),a))
    def fill(start):
        n=length-len(public_ids(encoder(),add(start)))
        for i in (0,-1,1,-2,2):
            b=add(pad(start,n+i))
            if len(public_ids(encoder(),b))==length:return b
        raise ValueError(('length',x['q'],length,n))
    assert not re.search('[0-9]',role)
    return dict(plain=original,neutral=fill(''),role=fill(role),structure=a)
def construct(mode,people,*params):
    assert mode=='speech' and not params
    _,s=package();roster=[];tasks={}
    for x in people:
        q=x['q'];m=s.get_item(q)['math'];inspect_math(q,m)
        for action in 'AH':
            plan=action+'CXNF'
            current=prompts(x,plan,m)
            leng=[]
            for arm in ARMS:
                messages=current[arm]
                ids=public_ids(encoder(),messages)
                assert len(ids)<2048 and all(x['sample_id'] not in v['content'] for v in messages)
                leng.append(len(ids))
                k=save_task(tasks,dict(messages=messages,ids=ids))
                roster.append(dict(u=x['u'],q=q,condition=arm+'_'+action,key=k,intro=None,plan=plan,
                   link=dict(status='declined',event=None,fact='',bridge=''),length=len(ids),image=x['image']))
            assert leng[0]<leng[1]==leng[2]==leng[3]
    assert len(tasks)==8*len({x['q'] for x in people})
    return roster,tasks
def run(out,split,gate):
    g=group(split,gate)
    roster,tasks=construct('speech',g)
    dump(out/'samples.jsonl',roster);dump(out/'tasks.jsonl',tasks.values())
    n=dict(mode='speech',extension='structure',gate=gate,params=[],split=split,design=config(),plan=sha(PRE),
           worker=sha(HERE/'worker.py'),n=len(roster),unique=len(tasks),people=len(g),
           tasks=sha(out/'tasks.jsonl'),api=0,updates=0)
    write(out/'verified.json',n);print(split,len(g),len(roster),len(tasks),min(z['length'] for z in roster),max(z['length'] for z in roster))
