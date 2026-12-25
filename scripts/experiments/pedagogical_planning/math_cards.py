"""Research-only mathematical checks. Never imported by the deployment planner or math writer."""
from .common import *
from .cohort import digest
from .panels import encode,encoder,read_plans,panel_arm,save_task,sample
from .events import bank
import ast,operator
# Variable role, checked relationship, matched misconception, x, requested answers, privileged clue.
CASES={
 '245':('儿子的年龄','5 * x - x = 24','5 * x + x = 24',6,[6],'两个人的年龄差对应两个人所占份数的差。'),
 '419':('盒子个数','15 * x - 10 = 12 * x + 5','15 * x + 10 = 12 * x + 5',5,[5],'球的总数相同。缺球时，实有球数小于按计划需要的球数。'),
 '1094':('小明原来比爸爸多的玻璃球数','x - 4 - 4 = -2','x - 4 + 4 = -2',6,[6],'转出方减少的同时接收方增加，两者都会缩小原来的差。'),
 '1101':('小青现在的巧克力块数','x + 3 * x = 32','x + 3 * x = 36',8,[8],'只在两人之间转移时，总数不变，倍数说的是转移之后。'),
 '1118':('除数','4 * x + 1 = 17','4 * x - 1 = 17',4,[4],'余下的部分没有分到完整的各组里，仍属于被除数。'),
 '2288':('除数','49 * x + 19 + x = 2019','49 * x - 19 + x = 2019',40,[1979],'除数与商的乘积只覆盖整除的部分，余数也是被除数的一部分。'),
 '1105':('变化后小兰的邮票数','x + 3 * x = 80 + 10 - 6','x + 3 * x = 80 + 10 + 6',21,[53],'倍数描述变化之后。外部增加和用掉的邮票对总数的影响相反。'),
 '2287':('除数','22 * x + 5 = 137','22 * x - 5 = 137',6,[6],'被除数包括整组的数量，还包括不满一组的部分。'),
 '1106':('壮壮原来的苹果数','3 * x - 20 = x + 20 + 10','3 * x - 20 = x - 20 + 10',25,[75,25],'给出和收到在两方方向相反，已知的差距描述转移之后。'),
 '2277':('甲原有的巧克力数','x + 6 = 3 * ( x - 6 )','x + 6 = 3 * ( x + 6 )',12,[12],'转出的一方变少、接收的一方变多，比较的是转移后的数量。'),
 '2431':('除数','6 * x + 3 + x + 6 + 3 = 68','6 * x - 3 + x + 6 + 3 = 68',8,[51],'被除数包括整组和余量，四数之和还要把余数作为一个单独的数。'),
 '1337':('乙区现在的人数','2 * x + x = 561 - 40 + 10','2 * x + x = 561 - 40 - 10',177,[354],'倍数用两区现在的总人数，离开与进入对总人数的影响相反。'),
 '1982':('李老师的钱数','2 * x + x = 100 + 20','2 * x + x = 100 - 20',40,[60],'另给张老师的钱会使两人的合计增加，倍数在增加之后成立。'),
 '2278':('原来小林比小军多的张数','x - 5 - 5 = 0','x - 5 + 5 = 0',10,[10],'送出者减少和收到者增加都会使差距缩小，最终二人一样多。'),
 '1035':('小芳的年龄','3 * x - x = 12','3 * x + x = 12',6,[18],'年龄差对应的是两人份数之差，要求的是年龄较大的一方。'),
 '441':('柏树的棵数','x + 10 + x = 50','x - 10 + x = 50',20,[30],'总数包括两种树，杏树比作为基准的柏树更多。'),
 '1063':('学生人数','2 * x - 10 = x - 2','2 * x + 10 = x - 2',8,[8,6],'现有本数固定，缺少表示现有量低于按计划分配需要的量。'),
 '2119':('花瓶个数','6 * x + 3 * 6 = 8 * x - 3 * 8','6 * x - 3 * 6 = 8 * x - 3 * 8',21,[144],'剩下还可装瓶表示有余，空瓶表示不足，瓶数都要化为花朵数。'),
 '1296':('小朋友人数','6 * x - 10 = 8 * x - 24','6 * x - 10 = 8 * x + 24',7,[32],'两种分法都是缺少，实际总数在两种方案中都低于计划量。'),
 '3641':('男生人数','x + 2 * x + 2 = 320','x + 2 * x - 2 = 320',106,[106],'女生人数超过男生的两倍，总数还要包括男生。')}
def actual(q,x):
    # Independent direct substitution in the original story, including inverse and remainder checks.
    if q=='245':return 5*x-x==24,[x]
    if q=='419':return 15*x-(12*x+5)==10,[x]
    if q=='1094':return (x-4)+2==4,[x]
    if q=='1101':return 32-x==3*x and x+4>=4,[x]
    if q=='1118':return divmod(17,x)==(4,1),[x]
    if q=='2288':return divmod(2019-x,x)==(49,19),[2019-x]
    if q=='1105':return (80-(x+6))+10==3*x,[80-(x+6)]
    if q=='2287':return divmod(137,x)==(22,5),[x]
    if q=='1106':return 3*x-20-(x+20)==10,[3*x,x]
    if q=='2277':return x>6 and x+6==3*(x-6),[x]
    if q=='2431':return divmod(68-6-3-x,x)==(6,3),[68-6-3-x]
    if q=='1337':return 561-(x-10)-40==2*x and x>=10,[2*x]
    if q=='1982':return 100-x+20==2*x,[100-x]
    if q=='2278':return 30-5==30-x+5,[x]
    if q=='1035':return x+12==3*x,[x+12]
    if q=='441':return 50-x==x+10,[50-x]
    if q=='1063':return 2*x-(x-2)==10 and x>2,[x,x-2]
    if q=='2119':return x>3 and 8*(x-3)-6*x==3*6,[8*(x-3)]
    if q=='1296':return 8*x-(6*x-10)==24 and 6*x>10,[6*x-10]
    if q=='3641':return 320-x-2==2*x,[x]
    raise KeyError(q)
def parse(s):
    def solve(t,x):
        if type(t)==ast.Name and t.id=='x':return x
        if type(t)==ast.Constant and type(t.value)==int:return t.value
        if type(t)==ast.UnaryOp and type(t.op)==ast.USub:return -solve(t.operand,x)
        assert type(t)==ast.BinOp
        op={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul}[type(t.op)]
        return op(solve(t.left,x),solve(t.right,x))
    a,b=[ast.parse(t.strip(),mode='eval').body for t in s.split('=')]
    return lambda x:solve(a,x)==solve(b,x)
def check(q):
    role,good,foil,x,y,tip=CASES[q]
    a,b=parse(good),parse(foil)
    assert a(x) and not b(x) and actual(q,x)==(True,y)
    assert [j for j in range(1,2500) if actual(q,j)[0]]==[j for j in range(1,2500) if a(j)]==[x]
    ids=[encode(s)+[151645] for s in (good,foil)]
    assert len(ids[0])==len(ids[1]) and sum(k!=l for k,l in zip(*ids))==1
    assert not re.search(r'[0-9=+*]',tip)
    return dict(q=q,body=bank()[q]['body'],role=role,relation=good,counterexample=foil,x=x,answers=y,clue=tip,ok=True)
def tail(role,note):
    extra=('核查备忘：'+note+'\n') if note is not None else ''
    return '<|im_end|>\n<|im_start|>user\n'+extra+'现在只核对本题的一步数学关系。用 x 表示'+role+'，只输出一个关于 x 的等式，不求解。<|im_end|>\n<|im_start|>assistant\n'
def neutral(role,tip):
    # Match token count in the complete dialogue suffix with natural, task-neutral text.
    n=len(encode(tail(role,tip)))
    for a in ['请','请你','现在请','这次请','请先','现在请你','在这里请你','接下来请你']:
        for b in ['阅读题目','认真阅读题目','仔细阅读本题文字','完整阅读题目中的条件','仔细读一遍题目中的每一句话','完整核对现在看到的题目文字和全部条件']:
            for c in ['。','，再作答。','，然后作答。','，再检查一遍。','，看清要求后作答。','，然后仔细检查你的表述。','，检查一下你的表述是否清楚。','，注意理解其中每句话的意思，再核对自己的表述。','，再仔细核对每句话的意思，看看有没有看错的地方。']:
                text0=tail(role,a+b+c)
                if len(encode(text0))==n:return text0
    raise ValueError((n,role))
def make(group,plans,card_check):
    check0=load(pin(card_check,root=NEW));assert check0['verified'] and check0['file']==sha(HERE/'math_cards.py')
    m=read_plans(group,plans);roster=[];tasks={}
    for t in group:
        q=t['q'];p=m[t['u'],'own'];a=panel_arm(t,'own')
        role,good,foil,x,y,clue=CASES[q]
        alt=int(digest('1218/'+str(t['u']))[:4],16)%2
        texts=[good,foil] if alt==0 else [foil,good]
        assert encoder().decode(p['tokens'])==p['choice']
        for c,n in [('plain',tail(role,None)),('neutral',neutral(role,clue)),('privileged',tail(role,clue))]:
            ids=a['ids']+p['tokens']+encode(n)
            job=dict(messages=a['messages'],plan_tokens=p['tokens'],tail=n,ids=ids,texts=texts,
                        alternatives=[encode(s)+[151645] for s in texts])
            task=save_task(tasks,job)
            roster.append(dict(u=t['u'],q=q,condition=c,answer_index=alt,key=task,student_plan=p['choice'],student_job=p['key']))
        assert len(tasks[roster[-1]['key']]['ids'])==len(tasks[roster[-2]['key']]['ids'])
    return roster,tasks
def run(out,roster):
    group=rows(pin(roster,'samples.jsonl',NEW))
    assert set(t['q'] for t in group)==set(CASES)
    data=[]
    for q,(role,g,f,x,y,tip) in CASES.items():
        t=check(q);n=neutral(role,tip)
        assert len(encode(n))==len(encode(tail(role,tip))) and n!=tail(role,tip)
        data.append(dict(**t,neutral=n,count=len(encode(n))))
    dump(out/'samples.jsonl',data)
    write(out/'verified.json',dict(verified=True,items=len(data),file=sha(__file__),roster=roster,api=0,updates=0))
    print('checked paired equations',len(data))
