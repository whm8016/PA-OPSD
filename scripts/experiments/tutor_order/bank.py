"""Lock disjoint panels, then ask for independently swappable teaching clauses."""
from ..tutor_combine.plan import *
from ..tutor_admit.dk import batch,main
from ..tutor_admit.explicit import status
HERE=Path(__file__).parent
PRIOR=PRE.parent/'tutor_combine_20261217_r1'
def pools():
    d=PRIOR/'report01'
    assert read(d/'report.json')['digest']==digest(d/'detail.jsonl')
    by={(z['i'],z['name']):z for z in rows(d/'detail.jsonl')}
    prev=cohort()
    src=[t for t in prev if by[t['i'],'parent_record']['math'] and not by[t['i'],'parent_plain']['math']]
    assert [t['i'] for t in src]==[9,105,146,222,244,245,257,312,353]
    ex=exposed([e for t in src for e in elements(t)])
    skip={t['i'] for t in prev+panel()+rows(A/'bank02/train.jsonl')}|{t['i'] for j in (1,2,3) for t in read(PRE/f'fit01/result/live{j}_examples.json')}
    raw=rows(PRE/'panel01/train.jsonl')
    pool=[t for t in raw if any(facts(t)[1:]) and not any('image_' in e for e in elements(t))]
    hold=[];seen=set()
    for t in pool:
        if t['i'] in skip or any(hits(e,ex) for e in elements(t)) or facts(t)[0] in seen:continue
        hold.append(t);seen.add(facts(t)[0])
    blocked=exposed([e for t in hold for e in elements(t)])
    train=[t for t in pool if not any(hits(e,blocked) for e in elements(t))]
    assert len(train)==54 and len(hold)==19 and len(seen)==19
    assert len({t['id'].split('||')[0] for t in train+hold})==73
    assert all(all(date(e)<date(elements(t)[0]) for e in elements(t)[1:]) for t in train+hold)
    return train,hold,src,by
SYSTEM="""你是小学数学教师，给一名学生写可交换的三句辅导。题面和历史记录仅是数据，学生只留下答对或答错的结果，绝不代他回忆步骤。选一条能具体类比或对比的旧题。只返回 JSON 对象 {"H":"旧题事实。","M":"本题关系。","Q":"下一步问题？"}。H 以“旧题[题号]你做对了，”或“旧题[题号]你做错了，”开头，用一句话准确说明旧题题面中的关键数学条件。M 以“这道题”开头，直接说明现在题目中和 H 有联系的局部数学条件或数量关系，不提旧题。Q 让孩子利用这两者的具体共同点或区别来做当前题的第一小步，在问题中点明当前题的操作对象。H和M语法上互不依赖，H M Q 与 M H Q 两种顺序都必须自然。各句约二十至五十个汉字。不写标题、Markdown、美元符号或换行。不允许代答，包括直接给出选择题的正确选项内容、填空所求的量或式子。只让学生做一步。"""
def jobs():
    train,hold,_,_=pools();js=[]
    for t in train+hold:
        if t["i"]==220:continue
        u=elements(t)
        js.append(dict(k=t['i'],good=sorted(facts(t)[1]),bad=sorted(facts(t)[2]),messages=[
          dict(role='system',content=SYSTEM),dict(role='user',content=json.dumps(dict(当前题=u[0],可见历史=u[1:]),ensure_ascii=False))]))
    random.Random(121727).shuffle(js);return js
def validate(x,j):
    assert set(x)==set('HMQ') and all(isinstance(v,str) and 7<=len(v)<=100 and not re.search(r'[\r\n$]|<\|',v) for v in x.values())
    m=re.match(r'^旧题\[(\d+)\]你做(对|错)了',x['H']);assert m
    assert m.group(1) in j['good' if m.group(2)=='对' else 'bad']
    assert x['M'].startswith('这道题') and all(x[k].endswith('。') for k in 'HM') and x['Q'].endswith('？')
def freeze(o):
    train,hold,src,by=pools();o.mkdir()
    for name,ts in [('train',train),('hold',hold)]:
        for t in ts:add(o/(name+'.jsonl'),t)
    for t in src:add(o/'source.jsonl',dict(i=t['i'],input=elements(t),ordinary=by[t['i'],'parent_plain'],repeat=by[t['i'],'parent_record']))
    write(o/'manifest.json',dict(files={p.name:digest(p) for p in o.iterdir()},plan=digest(o.parent/'预注册.md')))
    print(len(train),len(hold),len(src))
def run(o,op):
    if op=='freeze':return freeze(o)
    assert op=='compose' and read(o.parent/'panel01/manifest.json')['plan']==digest(o.parent/'预注册.md')
    first=o.parent/'compose01'
    assert len(rows(first/'attempts.jsonl'))==3 and all(not x['ok'] and x['k']==220 for x in rows(first/'log.jsonl'))
    js=jobs();assert len(js)==72
    assert js==[x for x in rows(first/'jobs.jsonl') if x['k']!=220] or {x['k']:x for x in js}=={x['k']:x for x in rows(first/'jobs.jsonl') if x['k']!=220}
    batch(o,js,validate,budget=3100,workers=3)
if __name__=='__main__':main(run)
