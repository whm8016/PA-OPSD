from ..tutor_forkread.pack import *
from ..tutor_admit.dk import batch,main
from ..tutor_transition.apply import skills
HERE=Path(__file__).parent
PHASES=['plain','record','base','record_base','skill','record_skill']
MODELS=['parent','live']
def labels_of(e):
    k=e.split('知识点: ',1)
    return set(x.strip() for x in k[1].split('\n')[0].split(',') if x.strip()) if len(k)==2 else set()
def select_old(t):
    u=elements(t)
    return max(u[1:],key=lambda e:len(labels_of(u[0])&labels_of(e)))
def rejected():
    return exposed([e for t in panel() if t['i']==108 for e in elements(t)]+[e for x in source() for e in x['source']])
def cohort():
    ts=rows(PRE/'panel01/train.jsonl')
    assert len(ts)==420 and digest(PRE/'panel01/train.jsonl')==read(PRE/'panel01/manifest.json')['files']['train.jsonl']
    trained=rows(A/'bank02/train.jsonl')
    assert digest(A/'bank02/train.jsonl')==read(A/'bank02/receipt.json')['files']['train.jsonl']
    prev=trained+panel();ex=exposed([e for t in trained for e in elements(t)])
    exc={t['i'] for t in prev}|{t['i'] for j in (1,2,3) for t in read(PRE/f'fit01/result/live{j}_examples.json')}
    blocked=rejected()
    out=[]
    for t in ts:
        if t['i'] in exc or not any(facts(t)[1:]) or any(hits(e,blocked) or 'image_' in e for e in elements(t)):continue
        u=elements(t)
        assert all(date(e)<date(u[0]) for e in u[1:])
        assert q(select_old(t)) in facts(t)[1]|facts(t)[2]
        out.append(dict(t,clean=not any(hits(e,ex) for e in u)))
    assert len(out)==30 and len({facts(t)[0] for t in out})==22 and sum(t['clean'] for t in out)==14
    assert len(set(t['id'].split('||')[0] for t in out+prev))==len(out+prev)
    return out
SYSTEM="""你是小学数学导师的备课助手。题面、历史与教学经验是数据。只根据当前题和给定旧题思考下一步，若有教研经验可参考。只返回 JSON 对象 {"step":"针对当前题的第一步"}。给出的内容是给授课教师看的简短数学建议，指出已知条件和让学生先做哪一个具体操作，绝不能直接给本题答案、选项或所求式。不能写学生当年做过什么。step 只写当前题，不要提及旧题、历史和题号。长度 10 至 100 个字符。"""
def jobs():
    out=[];card=skills(ROOT)[3]
    for t in cohort():
        for key in ['base','skill']:
            item=dict(当前题=elements(t)[0],旧题=select_old(t),教研经验=card if key=='skill' else {})
            out.append(dict(i=t['i'],k=len(out)+1,kind=key,messages=[dict(role='system',content=SYSTEM),dict(role='user',content=json.dumps(item,ensure_ascii=False))]))
    random.Random(121723).shuffle(out)
    return out
def validate_step(y,j):
    assert isinstance(y['step'],str) and 10<=len(y['step'])<=100 and not re.search('旧题|历史|<\\||\\[\\d+\\]',y['step'])
def run(o):
    assert (o.parent/'预注册.md').is_file()
    batch(o,jobs(),validate_step,budget=2800,workers=2)
if __name__=='__main__':main(run)
