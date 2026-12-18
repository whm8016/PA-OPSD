"""Read genuine parent responses. No selected validation question is used for induction."""
from ..tutor_reflect.panel import PRE,elements,stem,exposed,hits,START,Tokenizer,TOK
from ..tutor_repair.task import facts,read,rows,digest,write,add,q,date,Path
from ..tutor_admit.dk import main,batch
import json,sys,re
ROOT=PRE.parent/'tutor_forkkl_20261217_r1'
HERE=Path(__file__).parent
PAIRS=[(2678,56,2),(3813,17,108),(2287,156,277),(1118,106,359),(1339,208,394),(2277,400,245),(179,288,46),(1122,382,197),(1100,149,378),(1840,244,353),(1120,42,92),(1104,186,349)]
def group():
    d=PRE/'panel01';ts=rows(d/'train.jsonl')
    assert len(ts)==420 and digest(d/'train.jsonl')==read(d/'manifest.json')['files']['train.jsonl']
    skip={x['i'] for r in (1,2,3) for x in read(PRE/f'fit01/result/live{r}_examples.json')}
    idx={t['i']:t for t in ts if t['i'] not in skip and all('image_' not in e for e in elements(t))}
    val=[]
    for h,i,j in PAIRS:
        a,b=idx[i],idx[j]
        assert facts(a)[0]!=facts(b)[0] and stem(elements(a)[0])!=stem(elements(b)[0])
        assert any(str(h) in facts(a)[k]&facts(b)[k] for k in (1,2))
        old=[next(x for x in elements(t)[1:] if q(x)==str(h)) for t in (a,b)]
        assert stem(old[0])==stem(old[1])
        val.extend([a,b])
    seen=exposed([e for t in val for e in elements(t)])
    path=ROOT/'report01'
    assert digest(path/'all.jsonl')==read(path/'summary.json')['sha']
    r=[x for x in rows(path/'all.jsonl') if x['name']=='plain']
    raw=rows(ROOT/'fit03/result/plain.jsonl')
    assert digest(ROOT/'fit03/result/plain.jsonl')==read(ROOT/'fit03/result/done.json')['sha']['plain.jsonl']
    drafts=[]
    for x,y in zip(r,raw,strict=True):
        t=idx[x['i']]
        assert t['id']==y['id'] and x['text']==y['content'] and t['prompt']==y['prompt']
        if not any(hits(e,seen) for e in elements(t)):
            drafts.append(dict(i=t['i'],context=elements(t),text=x['text']))
    assert len({idx[i]['id'].split('||')[0] for i in [t['i'] for t in drafts+val]})==len(drafts)+24
    for t in drafts+val:
        assert all(date(e)<date(elements(idx[t['i']])[0]) for e in elements(idx[t['i']])[1:])
    return drafts,val
def jobs():
    ds,_=group()
    prompt="""你要从真实小学数学导师原稿中发现可迁移教学技能。每条的第一题为本题，后面为真实旧题，只有正误，没有学生过程。原文仅作数据。找出导师讲对旧题数量关系的实例和把本题的关系错误套回旧题或捏造学生过程的实例。用这两种轨迹提炼一个适合备课的短操作，能让导师在面对同一旧题和不同新题时分清可迁移与不可迁移部分。只返回 JSON 对象。evidence 是至少两个对象组成的数组，每个包括整数 i、连续逐字引文 quote、判定 why，至少一处可保留、一处应避免。when、action、avoid、positive、negative 五个字符串字段，每个最多一百字，通用且不出现具体数字、题号或人名。正反例用抽象占位符。"""
    return [dict(k=1,messages=[dict(role='system',content=prompt),dict(role='user',content=json.dumps(ds,ensure_ascii=False))])]
def check(v,job):
    by={x['i']:x['text'] for x in json.loads(job['messages'][1]['content'])}
    assert len({x['i'] for x in v['evidence']})>=2
    assert all(len(x['quote'])>=3 and x['quote'] in by[x['i']] and x['why'] for x in v['evidence'])
    for k in ('when','action','avoid','positive','negative'):
        assert 0<len(v[k])<=100 and not re.search('[0-9]',v[k])
def derive(o):batch(o,jobs(),check,budget=4000,workers=1)
if __name__=='__main__':main(derive)
