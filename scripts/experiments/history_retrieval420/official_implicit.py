"""Evidence alignment AFTER generation. Never use gold content at inference time.
Only unambiguous evidence with anchors is linked. Topic and ordinal hypotheses stay separate.
"""
import re
from collections import Counter
from .live import fields
from .live_coverage import EXTRA
from ..study_cards.harness.learn import mentioned

def explicit(text):
    return mentioned(text)|{next(k for k in m.groups() if k) for m in EXTRA.finditer(re.sub(r'\[\d+\]','',text))}

def mask(text):
    return EXTRA.sub('',re.sub(r'\[[\s\d,，、—至到~–-]+\]','',text))

def norm(t):
    return re.sub(r'[^一-龥a-zA-Z+×÷=]','',re.sub(r'question_\d+-image_\d+','',t)).lower()

def anchor(text,cur,h):
    lead=re.split(r'[\n。！？]|这道题|这道新题|这一次|现在我们',mask(text)[:135],maxsplit=1)[0]
    if not re.search(r'那道|上次|刚|之前|原来|曾|过去|以前|还记得|记得|早些|[月天]前|连续|上回|做过|最近|前面|那几道|上个',lead):
        lead=mask(text)[:105].split('\n')[0]
    first=mask(text).split('\n')[0][:115]
    if re.search(r'\d月\d+日|\d天前|\d[:：]\d\d',first):
        lead=first
    lead=re.sub(r'(\d)\s+(?=天前|月)',r'\1',lead)
    claim=bool(re.search(r'那道|上次|刚|之前|曾经|以前|记得|早些|[月天]前|连续|上回|做过|最近|前面|那几道|上个|准确率|正确率|隔了',lead))
    outcome='正确' if re.search('做对|答对|算对|成功|做得非常棒|做得特别棒',lead) else None
    when=fields(cur)['date']
    day=re.search(r'(\d{1,2})月(\d{1,2})[日号]',lead)
    clock=re.search(r'(\d{1,2})[:：](\d{2})',lead)
    days=re.search(r'(\d+)天前',lead)
    month=re.search(r'(\d{1,2})月份',lead)
    dated=bool(day or clock or days or month or '今天早些' in lead)
    targets=[]
    cid=fields(cur)['qid']
    q=norm(cur.split('知识点:')[0])
    phrases={s[i:i+n] for s in re.findall('[一-龥+×÷=]{2,}',lead) for n in range(2,10) for i in range(len(s)-n+1)
             if s[i:i+n] not in q and s[i:i+n] not in ('小同学','做得','一道题','这道题','这道','题目','同学','问题','小朋友','之前','以前','刚才','表现','答案','正确','知道','一个','结果','计算','数的','两个','有一','现在','如果','可以','有个','小明','这类','解题','这次','我们','那么','练习','用了','一起','已经','老师','数字','多少','应用题','填空','单选')}
    phrases={w for w in phrases if not re.search(r'^(的|这|你|我|是|当|有|在|一[个位]|那|能)|[的是个了在]$|题目|数的|方法|可能|题里|计算|小明|厘米|正确|一道|小朋|同学|小红|答案|表现|特别|公式|问题|已经|非常|这类|小时|多少|一个|一样|两个|知道|解出|数量|上次|成功|算出|结果|类似|准确|还有|只要|时间是|找出|看看|好朋友|有没有|这样|甲乙|数字|分别|前面|里面|如果|单选|填空|总数|总人数|有多|就是|可以|小朋友|看图|发现|条件|第一|最后|注意|想到|关系|两道|相同|小学|一起|解方程|数是',w)}
    stems={}
    for i,t in enumerate(h,1):
        f=fields(t);dt=f['date']
        if f['qid']==cid:continue
        if day and (dt.month,dt.day)!=tuple(map(int,day.groups())):continue
        if month and dt.month!=int(month[1]):continue
        if clock and (dt.hour,dt.minute)!=tuple(map(int,clock.groups())):continue
        if days and int(days[1]) not in ((when-dt).days,(when.date()-dt.date()).days):continue
        if '今天早些' in lead and dt.date()!=when.date():continue
        s=norm(t.split('知识点:')[0])
        stems[i]=s
        m=sorted((u for u in phrases if u in s),key=lambda u:(-len(u),u))
        terms=[v for v in f['concepts'] if len(v)>=3 and v in lead]
        targets.append(dict(pos=i,q=f['qid'],word=m[0] if m else '',tags=terms,result=f['result'],time=str(dt)))
    hits=[]
    if claim:
        for e in targets:
            w=e['word']
            recent=e['pos']>len(h)-5
            specific=bool(day or clock or month or days or '今天早些' in lead)
            if outcome and e['result']!=outcome:continue
            if (specific or recent) and (len(w)>=3 or (specific and len(w)>=2 and w not in ("必须","起来","它们","一次","个数","数和","题里","图中"))) and sum(w in s for s in stems.values())==1:
                hits.append(e)
        if not hits and dated and len(targets)==1 and (clock or day) and not outcome:hits=targets
    if hits and len(hits)>1 and not re.search('和|、|与|分别|几道|两道',lead):
        hits=[]
    if len(hits)>3:hits=[]
    hints=[e for e in targets if e['tags'] or len(e['word'])>=2 or dated] if claim else []
    kind='候选可定位' if hits else '多解或弱线索' if hints else '泛指或缺证据' if claim else '无具体引用线索'
    return dict(status=kind,lead=lead,links=hits,hints=hints,conflict=[e['q'] for e in hits if outcome and e['result']!=outcome],
                unsupported_duration=bool(re.search(r'算得很快|用时|秒就|速度很快',lead)))

def corroborate(record,primary):
    record['supported_positions']=[e['pos'] for e in record['links'] if e['pos'] in primary]
    record['review_only']=True
    return record

def inspect(text,cur,h,positions,primary=None):
    q=fields(cur)['qid']
    cit=explicit(text)-{q}
    shown={fields(h[i-1])['qid'] for i in positions}
    if cit:
        return dict(status='明示题号',explicit=sorted(cit),outside=sorted(cit-shown))
    a=corroborate(anchor(text,cur,h),positions if primary is None else primary)
    return dict(**a,outside=sorted({e['q'] for e in a['links']}-shown))
