"""Same per-response check across initial, refreshed, and deployment drafts."""
from .panel import *
from ..tutor_admit.assess import blind,labels,p_exact
from ..tutor_admit.judge import SYSTEM,validate
from ..tutor_admit.explicit import status
from ..tutor_admit.dk import main,batch
from ..tutor_balance.feedback import campus
from collections import Counter
def evaluate(o,run,phase,*arms):
    b=o.parent
    assert phase in ['fit','reserve']
    ts=rows(b/f'panel01/{phase}.jsonl')
    data={}
    for key in arms:
        path=b/('start01/'+phase+'.jsonl' if key=='parent' else run+'/'+key+'.jsonl')
        if key=='parent' and phase=='reserve':assert digest(path)==read(b/'start01/done.json')['sha'][path.name]
        group=rows(path)
        for x,t in zip(group,ts,strict=True):
            assert all(x[k]==t[k] for k in ['i','id','prediction','prompt'])
        data[key]=group
    name=o.name+'_blind';src=b/name;src.mkdir()
    blind(src,ts,data)
    people={t['i']:t for t in ts};jobs=[]
    for v in rows(src/'blind.jsonl'):
        t=people[v['i']];u=elements(t)
        item=dict(当前题=u[0],可见历史=u[1:],导师原文=v['text'])
        jobs.append(dict(k=v['j'],allowed=sorted(facts(t)[1]|facts(t)[2]),messages=[
             dict(role='system',content=SYSTEM),dict(role='user',content=json.dumps(item,ensure_ascii=False))]))
    campus(lambda:batch(o,jobs,validate,budget=4300,workers=5))
    dest=b/(o.name+'_score')
    by=labels(dest,name,o.name)
    table={};scores={}
    for key in arms:
        count=Counter()
        for t in ts:
            x=by[t['i'],key]
            x['checked']=x['ok'] and status(t,x['text'])
            x['linked']=x['checked'] and x['use']
            scores[key,t['i']]=x
            add(dest/'audit.jsonl',x)
            count.update({k:int(x[k]) for k in ['ok','use','checked','linked','math','history','assume','no_step','direct','unclear','missing','limit']})
        table[key]=dict(count)
    paired=[]
    for idx,key in enumerate(arms):
        for ref in arms[:idx]:
            for k in ['linked','checked','math','history','assume','direct']:
                ds=[int(scores[key,t['i']][k])-int(scores[ref,t['i']][k]) for t in ts]
                paired.append(dict(arm=key,ref=ref,measure=k,rise=ds.count(1),fall=ds.count(-1),p=p_exact(ds)))
    result=dict(n=len(ts),counts=table,paired=paired,sha=digest(dest/'audit.jsonl'),paths={k:digest(src/(k+'.jsonl')) for k in ('people','links','blind')})
    write(dest/'summary.json',result)
    print(table)
if __name__=='__main__':main(evaluate)
