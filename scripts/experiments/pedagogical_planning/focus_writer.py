"""Optional second math renderer. The earlier renderer and all evidence checks stay intact."""
from .compose_live import Harness
from .release_binding import ticket
from .step_writer import Writer, GENERAL, _who
from .step_arithmetic import solve
from dataclasses import dataclass
import re

def printed(expr):
    if not re.fullmatch(r'[0-9]+(?:[-+*][0-9]+)*',expr):
        raise ValueError('unsupported printed arithmetic')
    return expr.replace('+','＋').replace('-','－').replace('*','×')

@dataclass(frozen=True)
class Branch:
    ask: tuple[str,str,str]
    hint: str
    after: tuple[str,str,str]
    def render(self,level,follow):
        ix='SFW'.index(follow)
        if level=='A':
            text=self.ask[ix]
        elif level=='H':
            text=self.hint+self.after[ix]
        else:
            raise ValueError('expected question or hint')
        if not text.endswith('？') or text.count('？')!=1 or len(text)>100:
            raise ValueError('bad first step')
        return text

def targets(m):
    return [f['expression'] for f in m['sought']]

def named(m,k):
    name=_who(m,k).replace('现在的','变化后的')
    if m['units'][k]=='人' and name[0] in '甲乙':
        return name[0]+'这边'+name[1:]
    return name

def quantity(m,d):
    """Represent what the blank means before using a sum or ratio."""
    op=m['op']
    want=targets(m)
    if op=='F' and want==['d']:
        return Branch((
            '这道除法要找的数在算式中叫什么？',
            '你会怎样用一个方框和已知数写出题中的除法算式？',
            '怎么检查你放方框的位置和题目要求一致？'),
            f'把题目写成{d["n"]}÷□＝{d["k"]}……{d["r"]}，方框里要填的是除数。',(
            '算式里的哪一个数表示还没有分完的部分？',
            '你能把这个带方框的除法改写成一道乘加算式吗？',
            '如果试填一个数，你要检查商和余数各是多少？'))
    if op=='G':
        b,l=m['roles']['b'],m['roles']['l']
        goal={('b',):'要找的是□',('b','l'):'要找的是这两个数'}[tuple(want)]
        return Branch((
            '题目要找谁的年龄，指的是哪一年？',
            '你会用哪些符号表示两人今年的年龄，并标出要找的量？',
            '怎样检查自己圈出的年龄属于题目问的那一年？'),
            f'把{b}今年的年龄记作□，{l}今年的年龄记作△。{goal}。',(
            f'当{l}的年龄等于{b}今年的年龄时，{l}有多大，能用哪个符号表示？',
            f'怎样用这两个符号写出{l}比{b}大几岁？',
            f'怎样用两人较年轻时的年龄关系，检查哪个符号代表{b}今年的年龄？'))
    if op=='A':
        n,t=m['roles']['n'],m['roles']['t']
        number={'学生':'学生人数','儿童':'小朋友人数','盒子':'盒子数','花瓶':'花瓶数'}[n]
        total=t+'总数'
        goal={('n',):'最后要填的是□',('t',):'最后要填的是△',('n','t'):'两个空依次对应□和△'}[tuple(want)]
        return Branch((
            f'题目问的是{number}、{total}，还是两者都问？',
            f'怎样用符号分别表示{number}和{total}，并标出所求？' if len(want)==1 else
            f'你会用什么符号分别表示{number}和{total}，两个空怎样标？',
            f'怎样从空格旁边的字看出它问的是{number}还是{total}？' if len(want)==1 else
            '怎么检查填入两个空的量没有颠倒？'),
            f'用□记{number}，用△记{total}。{goal}。',(
            f'第一个方案里的{d["a"]}和方框代表的量有什么区别？',
            '按第一种分法，你能写出一个同时含□和△的等式吗？',
            '怎样利用数量单位检查两个符号有没有用反？'))
    if op not in ('S','D'):raise ValueError('unknown quantity')
    if m['conversion']=='带余':
        if want!=['l']:raise ValueError('unknown dividend goal')
        return Branch((
            '题目要你求除法里的哪个量？',
            '要找的数应该放在哪个位置，你能用□和△写出原来的除法吗？',
            '怎样检查你标出的未知量是题目最后要求的那个数？'),
            '把被除数记作△，除数记作□，题目要求的是△。',(
            '算式中哪个符号表示被分的总数？',
            '用这两个符号、商和余数能写出哪一道除法算式？',
            '怎样检查这两个符号在除法算式里的位置？'))
    if set(want)=={'l','b'} and len(want)==2:
        lo,hi=_who(m,'b'),_who(m,'l')
        return Branch((
            '两个空分别问谁，问的是哪一个时刻？',
            '能按空格的顺序写下两个未知量各自的含义吗？',
            '怎么检查填的两个量都是题目问的那个时刻的数量？'),
            f'先用□表示{hi}，用△表示{lo}，两个空按这个顺序填。',(
            '方框表示谁在什么时候的数量？',
            '用这两个符号怎么写出题中的倍数关系？',
            '你会用题目中的哪句话检查两个符号是否放对了位置？'))
    found=re.fullmatch(r'([lb])(?:([+-])(\d+))?',want[0])
    if not found:raise ValueError('unsupported target')
    k,sign,offset=found.groups()
    name=named(m,k)
    if sign:
        if m['conversion'] not in ('转移','一增一减','单增'):raise ValueError('unsupported change')
        eq='□'+('＋' if sign=='+' else '－')+offset
        # These reviewed forms ask for pre-change quantities, starting with the first blank.
        which='第一个空' if len(want)>1 else '题目'
        return Branch((
            f'{which}问的数量和{name}说的是同一时刻吗？',
            f'用你选的符号写一步算式，从{name}怎样得到{which}所问的数量？',
            f'怎样检查你写下的量属于{which}所问的时刻？'),
            f'用□表示{name}。{which}问的是变化前的数量，可以写成{eq}。',(
            f'式子中的{offset}代表谁的哪一次变化？',
            '你能照样写出另一个空格该填的量吗？' if len(want)>1 else
            '从变化前的量出发，怎样列式回到□？',
            '把这个量按题意再变一次，能回到□吗？'))
    if len(want)!=1:raise ValueError('unknown target sequence')
    other=named(m,'l' if k=='b' else 'b')
    return Branch((
        '题目要找谁的量，这个量在倍数关系中是什么角色？',
        '你打算用什么符号表示题目要求的量，再怎样表示另一个量？',
        '怎样检查你打算填入空格的量和题目问的是同一个量？'),
        f'用□表示{name}，用△表示{other}。题目问的是□。',(
        '在题中的倍数关系里，哪个符号表示一份？',
        '怎样用□和△写出题目的倍数关系？',
        '怎样利用题目中谁大谁小来检查□和△的位置？'))

def condition(m,d):
    """Use the stated constraints at the time or in the scheme in which they hold."""
    op=m['op'];conv=m['conversion']
    g=m['givens']
    if op=='F' and set(d)==set('nkr'):
        return Branch((
            f'题中余下的{d["r"]}算在已经分完的部分里吗？',
            '怎样用题里的数算出正好能分完的数量？',
            '你会怎样检查能正好分完的那部分有没有多算或少算？'),
            f'先去掉余数{d["r"]}，算{d["n"]}－{d["r"]}，剩下的正好能分完。',(
            '这个差在原题里表示哪一部分？',
            '接下来求除数，你能把这两步写成一个算式吗？',
            '怎样用余数检查这一步算得对不对？'))
    if op=='G':
        b,l=m['roles']['b'],m['roles']['l']
        return Branch((
            f'{d["a"]}岁和{d["c"]}岁分别指谁在什么时候的年龄？',
            '你会把题里给出的两个年龄标在时间线上的什么位置？',
            '怎样检查两个已知年龄有没有放错人或放错时间？'),
            f'画两行年龄表，把{d["a"]}岁放在{b}的较早一格，把{d["c"]}岁放在{l}的将来一格。',(
            f'在{b}是{d["a"]}岁的那一格，{l}的年龄等于谁今年的年龄？',
            '哪两格的年龄相同，能先写出一组等量关系吗？',
            '怎样用题中对较早时刻的描述检查年龄表？'))
    if op=='A':
        if d['r']==0:raise ValueError('requires a remainder')
        unit=m['units']['t']
        amount=printed(g['r']['expression'].lstrip('-'))
        text='少' if d['r']<0 else '多'
        note=f'按第一种分法，现有的{m["roles"]["t"]}比需要的{text}{amount}{unit}。'
        if conv=='增减组':
            note=f'按第一种装法，装满现有花瓶后还有{amount}朵。'
        return Branch((
            '第一种分法里，和实际总数相比较的另一个数量是什么？',
            '按第一种分法，你能用算式表示实际的总量吗？',
            '怎样根据题目里的余缺检查你第一种分法列的式子？'),
            note,(
            '换成第二种分法，实际数量比按要求分满时多还是少？',
            '换成第二种分法，你能列式表示实际的总量吗？',
            '怎样用题中的余缺检查第一种分法应当加还是减？'))
    if op not in ('S','D'):raise ValueError('unsupported condition')
    expr=g['g']['expression']
    unit=m['units']['l']
    if conv=='带余':
        more='-' in expr
        if more:
            v=re.fullmatch(r'(\d+)-(\d+)-(\d+)',expr)
            if not v or (int(v[2]),int(v[3]))!=(d['m'],d['e']):raise ValueError('unsupported sum')
            total=v[1]
            hint=f'{total}里还包括商和余数。先用{printed(expr)}得到被除数与除数的和。'
        else:
            total=printed(expr)
            hint=f'{total}只表示被除数与除数的和。用{total}减去除数，就得到被除数。'
        return Branch((
            f'题里所说的和{total}包括哪些量？',
            '你会怎样写出一个只含被除数和除数这两个未知量的和式？',
            '怎样对照题干检查自己写的和有没有漏项或重复计入某个数？'),
            hint,(
            '能说说这个和与题里的商和余数有什么关系吗？',
            '用□表示除数，根据两数的和该怎样表示被除数？' if more else
            '请把这个和的条件写成一个有两个未知数的等式，好吗？',
            '怎样把你写出的两个量放回原题，检查求和时是否漏掉了条件？'))
    if conv=='直接' and op=='D':
        lo,hi=_who(m,'b'),_who(m,'l')
        return Branch((
            f'{d["g"]}{unit}在题中表示谁和谁的年龄差？',
            '你会怎样用一道算式写出题中的年龄差？',
            '怎么检查写年龄差时有没有把两人的顺序弄反？'),
            f'年龄差可以写成{hi}－{lo}＝{d["g"]}{unit}。',(
            '这里的差和题中的倍数各表示什么？',
            '如果用□记较小的年龄，怎样把年龄差写成含□的等式？',
            '怎样解释这个减法中两个年龄的顺序？'))
    if op=='S':
        if conv=='转移':
            hint=f'从一人手里转给另一人，总数不变，合起来仍有{d["g"]}{unit}。'
        elif conv in ('一增一减','单增'):
            hint=f'先把数量变化算进去，变化后的总数可以写成{printed(expr)}（{unit}）。'
        else:raise ValueError('unsupported total')
        return Branch((
            '题中原有的总数和倍数关系分别说的是哪个时刻？',
            '倍数关系成立时的总数是多少，你能先列一步算式吗？',
            '怎样按题目给的变化检查你用的总数对不对？'),
            hint,(
            '这个总数和题目中的倍数关系对应同一个时刻吗？',
            '如果把较少的量看作一份，接下来求一份该怎么列式？',
            '沿相反的方向推回去，能得到原来的总数吗？'))
    if conv!='转移':raise ValueError('unsupported difference')
    v=re.fullmatch(r'2\*(\d+)(?:\+(\d+))?',expr)
    if not v or d['e']!=0:raise ValueError('unsupported exchange')
    step=v[1]
    after=m['roles']['b'].endswith('现')
    if after:
        hint=f'两人原来一样多，一方少{step}{unit}，另一方多{step}{unit}，现在相差{step}＋{step}（{unit}）。'
    else:
        hint=f'一方少{step}{unit}，另一方多{step}{unit}，两人的差就缩小了{step}＋{step}（{unit}）。'
    when='转手后' if after else '转手前'
    return Branch((
        '有一部分从一方转到另一方时，两边的数量各发生了什么变化？',
        f'你能用一步算式写出{when}两人的数量差吗？',
        '怎么检查你算数量差时有没有把两边的变化都考虑进去？'),
        hint,(
        '加式里的两个数各表示哪一方的变化？',
        '用这个差和题中的倍数求较少一方的数量，第一步怎么列式？' if after else
        '根据转手后的差，原来的差应该怎样列式？',
        '你能画两条线段，检查两人的差改变了多少吗？'))

def focus(m,level,start,follow):
    if start not in ('O','C'):raise ValueError('focus router')
    d=solve(m)['givens']
    return (quantity if start=='O' else condition)(m,d).render(level,follow)

class FocusWriter(Writer):
    def write(self,sid,q,t,plan):
        previous=super().write(sid,q,t,plan)
        if previous['reason']!='verified_form' or plan[1]=='L':
            return previous
        try:
            item=self.store.get_item(q)
            if item['question_id']!=q or ticket(item) not in self.reviewed:
                return dict(reason='not_reviewed',text=GENERAL)
            value=focus(item['math'],plan[0],plan[1],plan[4])
            return dict(reason='verified_form',text=value)
        except (TypeError,KeyError,ValueError,IndexError):
            return dict(reason='unverified',text=GENERAL)

class FocusHarness(Harness):
    """Use on the same static release and IDs as the earlier Harness."""
    def __init__(self,release):
        super().__init__(release)
        base=self._writer
        self._writer=FocusWriter(self._store,base.reviewed,version=base.version)
