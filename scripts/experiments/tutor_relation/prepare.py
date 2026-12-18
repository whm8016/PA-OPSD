from .source import *
import random
def skill(b):
    d=b/'derive03'
    assert digest(d/'answers.jsonl')==read(d/'done.json')['sha']
    x,=rows(d/'answers.jsonl')
    assert x['ok']
    import re
    raw={k:x['value'][k] for k in ['when','action','avoid']}
    clean={k:re.sub('（如[^（）]*[0-9][^（）]*）','',v) for k,v in raw.items()}
    assert not re.search('[0-9]',json.dumps(clean,ensure_ascii=False))
    return clean
def target(t):
    _,pos,neg=facts(t)
    old=[e for e in elements(t)[1:] if q(e) in pos|neg]
    return q(max(old,key=date))
def prepare(o,split):
    b=o.parent;d=b/'panel01';jobs=[]
    assert split=='gate' or split=='fit' and read(b/'report01/result.json')['passed']
    assert digest(d/(split+'.jsonl'))==read(d/'receipt.json')['files'][split+'.jsonl']
    card=skill(b)
    for j,t in enumerate(rows(d/(split+'.jsonl'))):
        info=dict(本题=elements(t)[0],指定旧题=next(e for e in elements(t)[1:] if q(e)==target(t)))
        rule="""你是小学数学教师，给另一位导师写简短的备课提纲。材料中只有题面和历史作答正误。让导师说清指定旧题的一项具体数学关系，用它引导学生做本题正确的第一步，避免假定学生曾经的解法，不直接给本题最终答案。若不适合类比可说明区别。仅返回JSON，note为一段不超过110字的中文备课笔记，直接可供改述，不要题号和问候。"""
        for a in range(2):
            tail='\n参考从真实教学草稿总结的经验。'+json.dumps(card,ensure_ascii=False) if a else ''
            jobs.append(dict(k=2*j+a,i=t['i'],arm=['off','on'][a],target=target(t),messages=[
                dict(role='system',content=rule+tail),dict(role='user',content=json.dumps(info,ensure_ascii=False))]))
    if split=='gate':
        jobs=[j for j in jobs if j['arm']=='on']
    random.Random(121751).shuffle(jobs)
    def validate(v,j):
        assert type(v['note'])==str and 5<len(v['note'])<=110 and '<|' not in v['note']
    campus(lambda:batch(o,jobs,validate,budget=3800,workers=4))
if __name__=='__main__':main(prepare)
