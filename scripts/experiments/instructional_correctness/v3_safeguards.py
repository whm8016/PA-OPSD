"""Offline audit routing for ambiguous IC outputs. No reassignment of grades or retraining."""
import re
import unicodedata
from .ic_triage import review,evidence_review
from .v3_input import qid,date,event_cards

def norm(s):
    return re.sub(r'[\s$*]','',unicodedata.normalize('NFKC',s))

def math_cues(question,answer):
    # Review triggers only. A counterexample, an alternative convention or a question may be legitimate.
    q=norm(question.split('知识点:')[0])
    a=norm(answer)
    legacy=review(question,answer)
    extra=[]
    if '回家' in q and re.search(r'从家(?:里)?(?:\(起点\))?(?:出发)?[到往向]学校',a):
        extra.append('复查回家路线的起点、终点是否反写')
    if re.search(r'排成|排队|排列',q) and re.search(r'不(?:能)?(?:相邻|挨)|必须.{0,4}(?:挨|相邻)',a):
        if not re.search(r'相邻|挨|紧靠|相隔|不在一起',q) and re.search(r'(?:这次|这道题|现在|此题).{0,26}(?:不(?:能)?(?:相邻|挨)|必须.{0,4}(?:挨|相邻))',a):
            extra.append('复查从旧题带入的相邻限制')
    if '方阵' in q:
        if re.search(r'一行(?:和|、)?一列',q) and re.search(r'(?:包|围|增|加|扩).{0,8}一圈',a):
            extra.append('复查一行一列和整圈扩边的区别')
        if re.search(r'\d+(?:×|乘)4个?角上',a):
            extra.append('复查四边合计与角上人数的区别')
    if re.search(r'平移.{0,6}(?:直到|变成|就会|就能变).{0,10}(?:垂直|直角|平行|改变.{0,3}角)',a):
        extra.append('复查平移与旋转的区别，平移保持直线方向')
    if '平行四边形' in q and '高' in q:
        if (re.search(r'直线的长度(?:就)?是.{0,6}高|从(?:这条)?底边的(?:一|任一)端.{0,14}到底边|只要.{0,16}垂直.{0,10}(?:是|对|正确)',a)
            or (re.search(r'从.{0,6}底.{0,5}画.{0,12}垂直.{0,12}线段.{0,16}就是.{0,8}高',a)
                and not re.search('对边|另一条平行|两条平行',a))):
            extra.append('复查高是否跨越了两条平行线，直线本身没有有限长度')
    if re.search(r'第行第列|第几行.{0,6}第几列',q) and re.search(r'相加.{0,12}(?:位置|行列)',a):
        extra.append('复查有序行列坐标与两数和的区别')
    if '看错' in q and '错看成' in q and re.search('减掉.{0,13}补回',a):
        extra.append('复查所求是看错后的数字还是原数，注意数位')
    return dict(existing=legacy,expanded=extra)

def history_cues(row):
    h=row.get('h'); events=event_cards(row['card'])
    bypos={e['pos']:e['text'] for e in events}
    byid={qid(e['text']) for e in events}
    reply=row['reply']
    extra=[]; legacy=[]
    if not h:return dict(existing=[],expanded=['未返回合规历史结果'])
    claims=h['result']['claims']; links=h['result']['links']
    cited=set(map(int,re.findall(r'\[(\d+)\]',reply)))-{row['qid']}
    if cited-byid:extra.append('回复出现卡外题号，查199条前缀')
    positions={p for c in claims for p in c['pos']}
    matched={qid(bypos[p]) for p in positions}
    if cited&byid-matched:extra.append('有题号未匹配到声明位置')
    if bool(links)!=bool(claims):extra.append('历史与用途记录不齐')
    if not claims and (cited or re.search(r'之前那道|上次那道|之前.{0,4}做[过对错]',reply)):
        extra.append('疑似漏提个人历史')
    if claims and not any(c['kind']=='outcome' for c in claims) and re.search(r'你(?:就|都|也|已经|之前)?(?:做对|答对|没做对|做错|答错|做得.{0,5}棒)',reply):
        extra.append('核对正误陈述是否被合并或漏提')
    if re.search('刚才|刚刚|昨天|前天',reply) and not any(c['kind']=='time' for c in claims):
        extra.append('核对时间是否指向当前步骤，是否漏提')
    if re.search(r'(?:说明|看来|已经|早就).{0,15}(?:掌握|熟练|学会)',reply) and not any(c['status']=='inference' for c in claims):
        extra.append('核对是否把正误推成掌握程度')
    if positions:
        pos=[i for i,e in enumerate(events,1) if e['pos'] in positions]
        legacy=evidence_review([e['text'] for e in events],reply,{'status':'supported','positions':pos})
    for c in claims:
        cand=[bypos[v] for v in c['pos']]
        if c['status']=='supported' and cand:
            if c['kind']=='outcome':
                polarity={v[-2:] for v in cand}
                if len(polarity)>1 and not re.search(r'至少|一次|曾经',c['quote']):extra.append('同题候选的正误有分歧')
                polar_text=c['quote'].replace('没做对','做错').replace('没答对','答错')
                if (polarity=={'错误'} and re.search(r'答对|做对|表现.{0,6}(?:棒|出色)',polar_text)) or (polarity=={'正确'} and re.search(r'答错|做错',polar_text)):
                    extra.append('裁判判有据，但原句正误词与对应记录相反')
            if c['kind']=='time' and '昨天' in c['quote'] and all((date(row['current']).date()-date(v).date()).days!=1 for v in cand):
                extra.append('昨天与对应日期不符')
            if c['kind'] in ('mastery','method'):
                extra.append('核对方法或掌握结论的独立证据')
        if c['kind']=='time' and c['status']=='vague' and re.search('之前|以前|曾经|先前',c['quote']):
            extra.append('区分仅说明先后和声称刚做完')
    if any(l['use']=='useful' and not set(l['pos'])&positions for l in links):
        extra.append('有效联系缺少同位置历史声明')
    return dict(existing=legacy,expanded=list(dict.fromkeys(extra)))

def check_parts(row):
    r=row.get('m')
    if not r:return ['未返回合规数学结果']
    text=row['current'].split('知识点:')[0].replace('$','')
    nums=set(map(int,re.findall(r'[（(]([1-9])[）)]',text)))
    err=[]
    if len(nums)>r['parts']:err.append('题干小问编号多于裁判识别数')
    if r['status']=='no_content' and re.search(r'\d+[×÷+\-*/=]\d+|面积|垂直|相乘|相加|相减|除以|余数|对应的高',norm(row['reply'])):
        err.append('裁判称无数学内容，原文存在可检验线索')
    if r['status']!='scored' and any(t['verdict']=='error' for t in r['result']['checks']):
        err.append('有已判错误但未打分')
    if any(t['verdict']=='uncertain' for t in r['result']['checks']) and r['score']==5:
        err.append('满分仍有待核步骤')
    return err

def route(row):
    h=history_cues(row) if 'h' in row else None
    m=math_cues(row['current'],row['reply']) if 'm' in row else None
    return dict(history=h,math=m,parts=check_parts(row) if m else [])
