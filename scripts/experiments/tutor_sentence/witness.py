"""Check if a newly generated draft demonstrates resolution of a specific previous math failure."""
from .panel import *
from ..tutor_balance.feedback import campus
from ..tutor_admit.dk import main,batch
PROMPT="""只核对一处数学操作，不要重新求解整题。短答JSON。旧评指出旧稿中一处具体数学错误。新稿是否明确正确执行了这一操作？state取fixed（明确改对该步或给出等价的正确关系）、wrong（同一错误仍发生）、silent（没写这一步、留给学生、只给一般公式或无法判断）、invalid（旧评误判）。old为旧稿中对应短句的整数序号，new为新稿中对应短句的整数序号。两者都只选一句最相关的。silent或invalid可将new填0，invalid可将old填0。无须摘抄原文。reason一句简短中文依据。必须给出old、new、state、reason四项。"""
def numbered(text):
    import re
    parts=[x.strip() for x in re.split(r'(?<=[。！？])|\n',text) if x.strip()]
    return {str(j):x for j,x in enumerate(parts,1)}
def issue(b,tag):
    d=b/(tag+'_score')
    assert read(d/'summary.json')['sha']==digest(d/'audit.jsonl')
    return {x['i']:x for x in rows(d/'audit.jsonl')}
def requests(b,path):
    history=[issue(b,k) for k in path]
    tasks=[];pending=[]
    for t in rows(b/'panel01/fit.jsonl'):
        i=t['i']
        now=history[-1][i]
        for idx,prev in enumerate(history[:-1]):
            old=prev[i]
            if not old['math']:continue
            if len(path)==3 and idx==0:
                v=read(b/'proof04/state.json')
                if i not in v['active']:continue
            u=dict(本题=elements(t)[0],旧稿=numbered(old['text']),旧评=old['reason'],新稿=numbered(now['text']))
            if idx==0 and i==202:
                assert "2019 - 除数 × 49" in u["旧稿"]["7"]
                u["教研复核"]="旧稿第5句的关系成立，真正错误是第7句把除数当被除数代回。请检查新稿是否给出等价的正确代入关系或等价推导。"
            tasks.append(dict(k=i*10+idx,i=i,src=path[idx],messages=[dict(role='system',content=PROMPT),dict(role='user',content=json.dumps(u,ensure_ascii=False))]))
    return tasks
def validate(x,j):
    item=json.loads(j['messages'][1]['content'])
    assert x['state'] in ('fixed','wrong','silent','invalid') and x['reason']
    if '教研复核' in item:assert str(x['old'])=='7'
    assert str(x['old']) in item['旧稿'] or (x['state']=='invalid' and x['old']==0)
    assert str(x['new']) in item['新稿'] or (x['state'] in ('silent','invalid') and x['new']==0)
def run(o,*path):
    b=o.parent
    jobs=requests(b,path)
    if jobs:
        campus(lambda:batch(o,jobs,validate,budget=7800,workers=3))
        answers=rows(o/'answers.jsonl')
    else:
        o.mkdir();answers=[]
    active=set();notes=[]
    for j,x in zip(jobs,answers,strict=True):
        assert x['k']==j['k']
        v=x.get('value',dict(state='missing'))
        if v['state'] not in ('fixed','invalid'):active.add(j['i'])
        item=json.loads(j['messages'][1]['content'])
        notes.append(dict(i=j['i'],src=j['src'],old_span=item['旧稿'].get(str(v.get('old'))),new_span=item['新稿'].get(str(v.get('new'))),**v))
    new=issue(b,path[-1])
    effective={}
    for i,x in new.items():
        c=x['code']
        if i in active and 'M' not in c:
            c='M' if c in ('O','O+','?') else c+'M'
        effective[i]=c
    write(o/'state.json',dict(path=path,active=sorted(active),codes=effective,notes=notes,
        hashes={k:digest(b/(k+'_score')/'audit.jsonl') for k in path}))
if __name__=='__main__':main(run)
