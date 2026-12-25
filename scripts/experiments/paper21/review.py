"""Quote-bound current-draft review. Reject any correction with ambiguous location."""
import re
if __package__:
    from ..feedback21 import live as base
else:
    import base_live as base

def review_input(tok,row,parts):
    teacher=row['teacher'][-1]['content']
    assert teacher.startswith(row['public'][-1]['content'])
    context=teacher.split('教学示范中可参考')[0]
    numbered='\n'.join(f"【{p['n']}】{p['text'].strip()}" for p in parts)
    task=("你是小学数学审稿老师，任务是找导师草稿中第一处明确的实质错误。核对数值、等式、已知量与所求、变化前后、历史事实，不能把没记录的解法当事实。"
          "图中看不见的条件不猜。只报一处，没错只写 OK。"
          "有错只写一行：段号|错处原文|错误理由。段号照抄草稿【】中的数字，不是错误序号。"
          "错处原文从草稿逐字摘取3至12个字以便定位。理由不超过35字，说明应检查的具体关系，不抄答案，不写改稿。")
    messages=[dict(role='system',content=task),dict(role='user',content='备课资料\n'+context+'\n草稿\n'+numbered+'\n只填首处错误的段号|错处原文|错误理由。没有错误填 OK。')]
    return base.ids(tok,messages)

def parse(text,parts,truncated=False):
    if truncated:return 'review_limit',[]
    line=text.strip()
    if line.upper() in ('OK','OK。'):return 'ok',[]
    if base.FORBIDDEN.search(line) or len(line.splitlines())!=1:return 'invalid',[]
    fields=[s.strip() for s in line.replace('｜','|').split('|')]
    if len(fields)!=3:return 'invalid',[]
    k,q,a=fields
    k=k.strip('【】')
    q=q.strip('“”「」"')
    if not k.isdigit() or not (3<=len(q)<=35) or not (5<=len(a)<=88) or not re.search('[一-龥]',a):
        return 'invalid',[]
    found=[p for p in parts if q in p['text']]
    if len(found)!=1:return 'nonunique',[]
    if re.search(r'\[\d+\]|【\d+】|改为[：:]|正确答案[应为是]',a):
        return 'unsupported',[]
    p=found[0]
    return 'valid',[dict(n=p['n'],quote=q,advice=a,end=p['end'],reported=k)]

def install():
    base.parse=parse
    base.review_input=review_input
    base.REVIEW_LIMIT=96
if not __package__:
    install()
    from base_live import *
