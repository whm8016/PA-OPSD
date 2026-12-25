"""First-step program, using a trusted release and a frozen set of reviewed static item digests."""
from .release_binding import ticket,STATIC,LABEL,LATEST
from .step_arithmetic import solve
import re
INTRO={'O':'先认清题里的量。','C':'先理清题里的条件。','L':'先找数量之间的联系。'}
CLARIFY={'O':'题里哪个量的意思你还没弄清？','C':'题里哪一句条件让你卡住了？','L':'你拿不准的是哪两个量之间的关系？'}
GENERAL='题里哪句话需要我们先一起读一遍？'
def _who(m,k):
    r=m['roles'][k];unit=m['units'][k]
    if not re.fullmatch('[一-龥A-Za-z]{1,10}',r) or not re.fullmatch('[一-龥]{1,4}',unit):
        raise ValueError('unsupported_role')
    if r in ('被除数','除数','商','余数'):return r
    suffix={'岁':'的年龄','块':'的块数','张':'的张数','元':'的钱数','个':'的个数','人':'的人数','朵':'的朵数','只':'的只数','本':'的本数'}
    kind=suffix.get(unit,'的数量')
    when=''
    if r[-1] in '原现今':
        when=dict(原='原来',现='现在',今='今年')[r[-1]]
        r=r[:-1]
    if unit=='元' and r in ('李','张'):r+='老师'
    if m['context']=='果品':kind='的水果数量'
    r+=when
    return r+kind
def change(offset):
    return ('＋'+str(offset) if offset>0 else '－'+str(-offset)) if offset else ''
def make(m,help,start,follow):
    a=solve(m);op=a['op'];d=a['givens'];z=a['solution']
    if help=='U':return CLARIFY[start]
    if op in ('S','D'):
        lo=_who(m,'b');hi=_who(m,'l')
        n=d['m'];e=d['e']
        if n<1:raise ValueError('unsupported_multiple')
        relation='和' if op=='S' else '差'
        with_parts=not e and n>=2 and m['conversion']!='带余'
        if with_parts:
            hint=f'把{lo}看作1份，{hi}就是{n}份。'
            after=dict(S=f'题目里哪个条件说明了这{n}份的来历？',F=f'这两个量的{relation}相当于几份，能写一步算式吗？',
                       W=f'怎样用题里的倍数检查这两个量的{relation}占几份？')
        else:
            hint=f'用□表示{lo}，{hi}就能写成{n}×□{change(e)}。'
            after=dict(S='这里的常数项表示什么？' if e else '这个乘数表示什么？',F=f'你能用这个式子写出两个量的{relation}吗？',W='怎样用题里的条件检查这个式子？')
            if m['conversion']=='带余':after['S']=f'式子中的{e}在这道除法题里表示什么？'
        before=dict(S='题目里要比较的是哪两个量？',F=f'你会怎样用{lo}表示{hi}？',W='你准备怎样检查两个量的关系有没有写反？')
    elif op=='A':
        n=m['roles']['n'];t=m['roles']['t']
        if not all(re.fullmatch('[一-龥]{1,8}',r) for r in (n,t)):raise ValueError('unsupported_role')
        name=n+('人数' if m['units']['n']=='人' else '的个数')
        hint=f'用□表示{name}，按第一种分法，{t}的总量可写成{d["a"]}×□{change(d["r"])}。'
        before=dict(S='题里的两种分法中，哪些量始终相同？',F=f'按第一种分法，怎么写出实际有多少{t}？',W='怎么判断你列的式子符合题里的分配情况？')
        after=dict(S=f'式子里的{abs(d["r"])}代表什么？' if d["r"] else '这里的□在第二种分法中代表什么？',F='按第二种分法，怎样用□写出同一总量？',W='怎样用第一种分法的条件检查这个式子？')
    elif op=='F':
        before=dict(S='除法的四个量中，哪一个是题目要求的？',F='你会用算式怎样表示题目里的除法关系？',W='这个除法算式怎样才能验算？')
        if m['conversion'] in ('最大余数','最小除数'):
            hint='带余除法里，余数一定比除数小。'
            nextq='余数最大可以是多少？' if m['conversion']=='最大余数' else '除数最小可以是多少？'
            after=dict(S='这里要比较大小的是哪两个量？',F=nextq,W='如果余数和除数一样大，为什么还可以再除一次？')
        else:
            hint='被除数就是除数乘商，再加上余数。'
            nextq='先把题里的数放进这个关系，等式该怎么写？'
            if 'd' in z:nextq=f'从{d["n"]}里去掉余数{d["r"]}，还剩多少？'
            after=dict(S='这里的商和余数各是哪一个数？',F=nextq,W='怎样用题里的商和余数检查列出的算式？')
    elif op=='G':
        before=dict(S='两个年龄分别说的是谁、在什么时候的岁数？',F='你会怎样表示两者现在相差的岁数？',W='你会怎么检查两次说的年龄各属于谁？')
        hint='相差的岁数不变。从过去到现在、从现在到将来，各经过一段年龄差。'
        after=dict(S=f'过去{d["a"]}岁和将来{d["c"]}岁分别指谁？',F=f'较小者过去{d["a"]}岁，较大者将来{d["c"]}岁，这两个数间隔了几段年龄差？',W='怎样检查这两个年龄有没有放到对应的人的时间线上？')
    else:raise ValueError('unsupported_relation')
    answer=INTRO[start]+(hint+after[follow] if help=='H' else before[follow])
    if answer.count('？')!=1 or len(answer)>100:raise ValueError('length_or_question')
    return answer
class Writer:
    def __init__(self,store,reviewed,version=LABEL):
        if version not in (LABEL,LATEST):raise ValueError('unknown state schema')
        self.store=store
        self.version=version
        self.reviewed=frozenset(reviewed)
    def write(self,sid,q,t,plan):
        if not isinstance(plan,str) or not re.fullmatch(r'[AHU][OCL][KVJMX][PRBN][SFW]',plan):
            return dict(reason='bad_plan',text=GENERAL)
        try:
            state=self.store.get_state(sid,q,t,task='current_error',version=self.version)
            if state['version']!=self.version:raise ValueError('state schema')
            it=self.store.get_item(q)
            if state['item_version']!=STATIC or it['version']!=STATIC or it['question_id']!=q or ticket(it) not in self.reviewed:
                return dict(reason='not_reviewed',text=GENERAL)
            word=make(it['math'],plan[0],plan[1],plan[4])
            return dict(reason='clarification' if plan[0]=='U' else 'verified_form',text=word)
        except (KeyError,TypeError,ValueError):
            return dict(reason='unverified',text=GENERAL)
