"""Blind ratings of new users' free responses, by shared update budget."""
from .study import *
from .trace import ARMS

def run(o,stage,dk):
    b=o.parent;_,ts=cohort();assert rows(b/stage/'people.jsonl')==ts
    by=labels(o,stage,dk);assert len(by)==124
    table=stats(by)
    for k,v in table.items():
        for t in ts:
            x=by[t['i'],k];x['explicit']=explicit(t,x['text'])
            x['pass']=bool(x['ok'] and x['explicit']);x['link_ok']=bool(x['pass'] and x['use'])
            add(o/'full.jsonl',x)
        for f in ('explicit','pass','link_ok'):v[f]=sum(by[t['i'],k][f] for t in ts)
        print(k,v)
    diffs={}
    for k in ('fixed2','once2','perm2'):
        diffs[k]={}
        for f in ['pass','assume','history','math','direct','link_ok','no_step']:
            ds=[(facts(t)[0],int(by[t['i'],'live2'][f])-int(by[t['i'],k][f])) for t in ts]
            diffs[k][f]=paired(ds)
        print(k,diffs[k]['pass'])
    p=holm({k:diffs[k]['pass']['p'] for k in ['fixed2','once2']})
    write(o/'summary.json',dict(arms=table,paired=diffs,holm=p,sha=digest(o/'full.jsonl')))
def view(o,src):
    b=o.parent;_,ts=cohort()
    assert read(b/src/'summary.json')['sha']==digest(b/src/'full.jsonl')
    by={(x['i'],x['name']):x for x in rows(b/src/'full.jsonl')}
    panels=[];o.mkdir()
    for t in ts:
        i=t['i'];html=context(elements(t));tags=[]
        for k,title in [('live2','逐轮更新经验'),('fixed2','冻结首轮'),('once2','普通 SFT'),('perm2','错位分配')]:
            x=by[i,k]
            html+=card(title,x['text'],x['reason'],('通过' if x['pass'] else '未过')+' · '+x['code'])
        a=by[i,'live2']
        for y in ('fixed2','once2'):
            d=int(a['pass'])-int(by[i,y]['pass'])
            if d:tags.append(y+('up' if d>0 else 'down'))
        if a['math'] and not by[i,'fixed2']['math']:tags.append('math')
        panels.append(dict(html=html,filter=tags,title=f"训练池 {i}　·　当前题 {facts(t)[0]}"))
    page(o,'从头辅导.html','同样训练 24 步后，导师从头怎么写？','31 名学生 · 22 道题 · 全部普通输入。附加盲判与同句题号正误复核。',panels,
        dict(fixed2up='相对冻结转好',fixed2down='相对冻结转差',once2up='相对普通转好',once2down='相对普通转差',math='相对冻结新增数学错'))
if __name__=='__main__':{'report':run,'view':view}[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
