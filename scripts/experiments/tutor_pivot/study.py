"""Paired results and review of the full, freely continued responses."""
from .prepare import *
from ..tutor_admit.assess import labels,stats
from ..tutor_admit.analysis import paired,holm
from ..tutor_admit.explicit import status as explicit
from ..tutor_admit.lesson import page,card,context

def gate(arms):
    conditions={}
    v=arms['pooled']
    for k in ['plain','initial']:
        u=arms[k]
        conditions[k]=dict(enough=min(u['n']-u['unclear'],v['n']-v['unclear'])>=30,
            gain=v['pass']>=u['pass']+4,assume=v['assume']+3<=u['assume'],
            use=v['link_ok']>=u['link_ok'],**{f:v[f]<=u[f] for f in ('math','history','direct')})
    return dict(conditions=conditions,candidate=all(all(c.values()) for c in conditions.values()))

def run(o,stage,dk):
    b=o.parent;_,ts=cohort();assert rows(b/stage/'people.jsonl')==ts
    by=labels(o,stage,dk);assert len(by)==93
    table=stats(by)
    for k,v in table.items():
        for t in ts:
            x=by[t['i'],k];x['explicit']=explicit(t,x['text'])
            x['pass']=bool(x['ok'] and x['explicit']);x['link_ok']=bool(x['pass'] and x['use'])
            add(o/'full.jsonl',x)
        for f in ('explicit','pass','link_ok'):v[f]=sum(by[t['i'],k][f] for t in ts)
        print(k,v)
    diffs={}
    for k in ('plain','initial'):
        diffs[k]={}
        for f in ['pass','assume','history','math','direct','link_ok','no_step']:
            ds=[(facts(t)[0],int(by[t['i'],'pooled'][f])-int(by[t['i'],k][f])) for t in ts]
            diffs[k][f]=paired(ds)
        print(k,diffs[k]['pass'])
    p=holm({k:v['pass']['p'] for k,v in diffs.items()})
    g=gate(table);print(p,g)
    write(o/'summary.json',dict(arms=table,paired=diffs,holm=p,gate=g,sha=digest(o/'full.jsonl')))
def view(o,stage,src):
    b=o.parent;_,ts=cohort()
    assert read(b/src/'summary.json')['sha']==digest(b/src/'full.jsonl')
    by={(x['i'],x['name']):x for x in rows(b/src/'full.jsonl')}
    events=read(b/stage/'events.json')
    event={(x['i'],k):x for k,vs in events.items() for x in vs}
    panels=[];o.mkdir()
    for t in ts:
        i=t['i'];html=context(elements(t));tags=[]
        for k,title in [('plain','自然生成'),('initial','首轮经验'),('pooled','三轮经验')]:
            x=by[i,k];ev=event.get((i,k))
            stamp=''
            if ev:
                stamp='第'+str(ev['index']+1)+'个词元　'+ev['before']+' → '+ev['proposed']+'　原分布概率 '+format(ev['probability'],'.2%')+'　'
            html+=card(title,x['text'],stamp+x['reason'],('通过' if x['pass'] else '未过')+' · '+x['code'])
        a=by[i,'pooled']
        for y in ('plain','initial'):
            d=int(a['pass'])-int(by[i,y]['pass'])
            if d:tags.append(y+('up' if d>0 else 'down'))
        if a['math'] and not by[i,'plain']['math']:tags.append('math')
        panels.append(dict(html=html,filter=tags,title=f"训练池 {i}　·　当前题 {facts(t)[0]}"))
    page(o,'一句之后.html','说对旧题之后，导师怎样继续？','31 名学生 · 22 道题 · 三份原稿。反馈为北邮 DK 附加盲判与同句题号正误复核。候选词概率来自重复惩罚后的教师分布，未更新参数。',panels,
        dict(plainup='相对自然转好',plaindown='相对自然转差',initialup='相对首轮转好',initialdown='相对首轮转差',math='新增本题数学错'))
if __name__=='__main__':{'report':run,'view':view}[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
