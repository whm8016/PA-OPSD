"""Deployment path: no gold, future labels, donor histories, judge, or independent equations."""
from .events import bank,verify_event,canonical,fetch,key
from .cohort import family,eligible,choose
from .common import *
import datetime as dt
# Audit whitelist by common relationship, not by unseen student outcomes. New items default to no link.
CHECKED={k:set(q.split()) for k,q in {
    'remainder':'1118 1122 2287 2288 2424 2426 2431 2678',
    'transfer':'1094 1101 1106 1330 1331 1339 2277 2278 2621',
    'outside':'1095 1104 1105 1337 1982 2276',
    'offset':'1029 1162 1178 1246 2100 2230 3641 397 441 611',
    'gap':'1035 1140 245 344 612 618',
    'share':'1063 1066 1296 2119 414 417 418 419 644',
}.items()}
COMMON={
 'remainder':'两题都涉及有余数的除法，先分清谁除以谁。',
 'transfer':'两题都有从一方转给另一方的过程，注意谁给、谁收。',
 'outside':'两题都要分清总量变化前和变化后。',
 'offset':'两题都给了总数，还有一个量比另一个量的若干倍多一些。',
 'gap':'两题都给了两个量相差多少、一个是另一个的几倍。',
 'share':'两题都可比较两种分法，注意剩下或缺少的量指什么。'}
NAMES=('own','reverse','alias','none','total','other','low','high')
SLOT=['help','start','code','purpose','follow']
OPTIONS=['AHU','OCL','KVX','PRBN','SFW']
HELP={'A':'让学生自己发现关键关系，暂不说出具体算式或关键操作',
      'H':'明说一个正确的关键关系或操作，再请学生完成一小步',
      'U':'暂不判断需要多少帮助，先让学生指出卡在哪一步'}
START={'O':'量的含义与所求','C':'条件、变化或前后顺序','L':'连接已知与所求的关系'}
FOLLOW={'S':'请学生用自己的话指出一个量的含义','F':'请学生列出或补充一步算式','W':'请学生检查一个关系并说明理由'}
ACTION={'P':'借做对的旧题引入','R':'回顾一次错题','B':'只比较两题','N':'不提历史'}
def valid_static(q):
    return q in bank() and eligible(q) and q in CHECKED.get(family(q),set())
def bindable(t,c):
    if set(c)!={'event','support','mixed','attempts','also','rank'}:return False
    if type(c['event']) is not dict or not verify_event(t,c['event']):return False
    p,history=fetch(*key(t))
    x=c['event']
    if t['u']!=p['u'] or not valid_static(t['q']) or not valid_static(x['q']):return False
    if x['cluster']==bank()[t['q']]['cluster'] or x['t']>=t['t']:return False
    if x!=canonical(x) or c['support']!=family(x['q']) or c['support']!=family(t['q']):return False
    same=[e for e in history if e['q']==x['q']]
    if set(c['also'])!={e['i'] for e in same} or len(same)!=c['attempts']:return False
    if c['mixed'] is not (len({e['y'] for e in same})==2):return False
    if max(e['t'] for e in same)!=x['t'] or {e['y'] for e in same if e['t']==x['t']}!={x['y']}:return False
    return True
def candidates(t,arm):
    if arm not in NAMES:raise ValueError(arm)
    p,ev=fetch(*key(t))
    if t['u']!=p['u']:raise ValueError('incorrect student')
    if arm=='none' or not valid_static(t['q']):return []
    audited=choose(t)[0]
    if t['candidates']!=audited:raise ValueError('unexpected candidate list')
    approved=[c for c in audited if bindable(t,c)]
    z=[(code,c) for code,c in zip('JM' if arm=='alias' else 'KV',approved)]
    return z[::-1] if arm=='reverse' else z
def kinds(arm):
    return [x if j!=2 or arm!='alias' else 'JMX' for j,x in enumerate(OPTIONS)]
def normalize(s):return re.sub(r'[\u200b-\u200f\ufeff]','',s)
def state(t,arm):
    s=t['score']
    v={'low':.25,'high':.90,'total':s['total'],'other':s['other']}.get(arm,s['own'])
    return '总体参考值%.4f，局部参考值%.4f。'%(s['total'],v)
def messages(t,arm):
    # No question/learner identifiers enter the planner. The letters are local to this call.
    pairs=candidates(t,arm)
    b=bank()
    context='\n'.join('%s｜%s｜%s'%(code,'对' if c['event']['y'] else '错',normalize(b[c['event']['q']]['body'])) for code,c in pairs)
    summary=state(t,arm)
    alias='、'.join(kinds(arm)[2][:-1])
    system='你在为小学生刚刚做错的一道题准备第一轮辅导。只选择教学计划，不作答。只能用这名学生题目前的记录。正误不能证明采用了某种方法。'
    prompt=('错题：'+normalize(b[t['q']]['body'])+'\n'+summary+
        '两个值只供决定帮助程度，数值越高通常越可让学生自己先想。不能把它们当作个人事实或断定错因。'
        '\n可选的真实旧题（代号｜这次作答｜题干）：\n'+(context or '没有可用旧题。')+
        '\n依次选以下五项，按顺序输出五个大写字母。'
        '\n帮助：A先问，H先给关系再问，U暂不判断先澄清。'
        '\n起点：O量的含义，C条件与变化，L关键关系。'
        '\n证据：仅从上面实际列出的'+alias+'选择一条有帮助的旧题，或X不选。'
        '\n用途：P借做对的旧题，R回顾错题，B只比较，N不引用。没有记录时必须选择X和N。'
        '\n追问：S说出量的含义，F试列一步，W检查关系。')
    return [dict(role='system',content=system),dict(role='user',content=prompt)]
def message_hash(messages):
    return hashlib.sha256(json.dumps(messages,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def request_id(t,arm):
    # Remains local to the server. Even coincidentally identical text cannot move between students.
    return message_hash(dict(key=key(t),student=t['u'],version='lock01',arm=arm,
          events=[(code,c['event']['i']) for code,c in candidates(t,arm)],chat=messages(t,arm)))
def decision(t,arm,plan,request_hash):
    """Rebuild card map in trusted scope; ignore any free-text claim or model-supplied q/time."""
    if request_hash!=request_id(t,arm):raise ValueError('stale request')
    if type(plan)!=str or len(plan)!=5 or not all(c in allowed for c,allowed in zip(plan,kinds(arm))):
        return dict(status='invalid_syntax',event=None,fact='',bridge='')
    code=plan[2];use=plan[3];lookup=dict(candidates(t,arm))
    empty=dict(event=None,fact='',bridge='')
    if code=='X' and use=='N':return dict(status='declined',**empty)
    if code=='X' or use=='N':return dict(status='inconsistent',**empty)
    if code not in lookup:return dict(status='missing',**empty)
    c=lookup[code]
    if not bindable(t,c):return dict(status='mismatch',**empty)
    e=c['event']
    if (use=='P' and e['y']!=1) or (use=='R' and e['y']!=0):
        return dict(status='conflict',**empty)
    date=dt.datetime.fromisoformat(e['t']).strftime('%Y-%m-%d %H:%M:%S')
    result=('答对了' if e['y']==1 else '答错了')
    fact=f"{date}，你在题[{e['q']}]的这次作答中{result}。"
    bridge=COMMON[c['support']]
    return dict(status='accepted',event=e,fact=fact,bridge=bridge,mixed=c['mixed'])
def math_input(t,plan):
    """Current-only math channel, independent of a history's ID, its success label and scores."""
    stem=normalize(bank()[t['q']]['body'])
    s='你是小学数学导师。只写对学生说的下一步。不要说自己看过学生的记录，不提历史、题号、能力、诊断和最终答案。'
    u=f"学生刚做错的题：{stem}\n从{START[plan[1]]}入手。{HELP[plan[0]]}。{FOLLOW[plan[4]]}。只问一个问题，最多两句，不超过70个汉字。"
    return [dict(role='system',content=s),dict(role='user',content=u)]
def intro_input(t,plan,link):
    assert link['status']=='accepted' and verify_event(t,link['event'])
    e=link['event']
    s='你是数学导师。只生成一句客观的练习回顾，后续讲解由其他人负责。'
    u=('本次用途：'+ACTION[plan[3]]+'。旧题作答记录：'+
      json.dumps(dict(题号=e['q'],时间=e['t'],结果='答对' if e['y'] else '答错'),ensure_ascii=False)+
      '。请准确复述记录。时间要写到秒，题号用方括号。明说这一次答对或答错，不归因，不提解法和其他信息。')
    return [dict(role='system',content=s),dict(role='user',content=u)]
def fence(body,ended):
    """Restricted phrase screen only. This is not a proof of mathematical truth or general faithfulness."""
    if not ended:return 'truncated'
    if not body.strip():return 'empty'
    if re.search(r'[\[【［]\s*\d+|第\s*\d+\s*题|题号|20\d{2}[-年]|(?:以前|过去|上次|那次|之前|原先|刚才|昨天|先前|曾经|记得你|那道|这两道|练过|学过|做过|旧题|历史|记录里|类似题|做对|答对|掌握|擅长|粗心|忘记|你已经会|回顾)',body):return 'historical_or_personal'
    return 'keep'
