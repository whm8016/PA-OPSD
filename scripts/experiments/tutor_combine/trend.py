"""Paired trajectory analysis on existing 7B adapters. No version selection."""
from .curve import *
from ..tutor_admit.lesson import page,card,context
from ..tutor_admit.official import original
from ..tutor_repair.task import split
from collections import defaultdict
import statistics
ORDER=['parent','live1','live2','fixed2','live','fixed']
NAMES=['训练前','第一轮共用','第二轮动态','第二轮冻结','第三轮动态','第三轮冻结']
TESTS={'first':['live1','parent'],'update':['live2','live1'],'frozen':['fixed2','live1'],
    'at2':['live2','fixed2'],'at3':['live','fixed'],'last':['live','live2'],'last_fixed':['fixed','fixed2'],
    'vs_start':['live','parent'],'vs_first':['live','live1'],'gap_change':['live','fixed','fixed2','live2']}
def summarize(data,people):
    table={};tests={}
    for k in ORDER:
        xs=[data[t['i'],k] for t in people]
        known=[x['score'] for x in xs if x['score']]
        sums={k:sum(x[k] for x in known) for k in DIMS+['avg','overall_score']}
        n=len(xs);m=n-len(known)
        table[k]=dict(n=n,missing=m,means={k:v/(n-m) if n>m else None for k,v in sums.items()},
            bounds=[(sums['avg']+u*m)/n for u in (1,5)],length=statistics.mean(x['n'] for x in xs))
    for key,names in TESTS.items():
        delta=[];lo=hi=0;equal=0
        for t in people:
            xs=[data[t['i'],k] for k in names]
            vs=[x['score']['avg'] if x['score'] else None for x in xs]
            equal+=len(set(x['key'] for x in xs))==1
            if all(v is not None for v in vs):delta.append((facts(t)[0],sum(v*(-1)**i for i,v in enumerate(vs))))
            for i,v in enumerate(vs):
                lo+=v*(-1)**i if v is not None else (-5 if i%2 else 1)
                hi+=v*(-1)**i if v is not None else (-1 if i%2 else 5)
        tests[key]=dict(paired=paired(delta),equal=equal,bounds=[lo/len(people),hi/len(people)])
    return dict(table=table,tests=tests)
def report(o,stage,score):
    b=o.parent;o.mkdir();ts=rows(PRE/'panel01/dev.jsonl')
    assert digest(PRE/'panel01/dev.jsonl')==read(PRE/'panel01/manifest.json')['files']['dev.jsonl']
    old,_=load_scores(A,PRIOR[:2]);new,_=load_scores(b,[score]);early,_=load_scores(A,[PRIOR[-1]])
    assert not set(new)&set(old)
    data={**old,**new};texts={}
    paths={'parent':original(A),'live':A/'cycle03/result/live_dev.jsonl','fixed':A/'cycle03/result/fixed_dev.jsonl'}
    paths.update({k:b/stage/'result'/(k+'.jsonl') for k in ROUTES})
    for name,f in paths.items():
        for t,x in zip(ts,rows(f),strict=True):
            i=t['i'];y=data[i,name]
            assert t['id']==x['id']==y['id'] and y['q']==facts(t)[0]
            assert hashlib.sha256((t['id']+'|'+x['content']).encode()).hexdigest()==y['key']
            if (i,name) in early:
                assert early[i,name]['key']==y['key'] and early[i,name]['score']==y['score']
            texts[i,name]=x['content']
            add(o/'items.jsonl',dict(y,text=x['content']))
    vis=PRE.parent/'matched420_bupt_20261215_r1/visibility_by_id.jsonl'
    assert digest(vis)==read(A/'check_dev01/report.json')['vis']
    mt={t['id']:t for t in rows(vis)}
    cut=[];train=rows(A/'bank02/train.jsonl')
    for t in ts:
        m=mt[t['id']]
        assert m['pred']==t['prediction'] and str(m['qid'])==facts(t)[0]
        assert all(date(e)<date(elements(t)[0]) for e in elements(t)[1:])
        assert not any(t['id'].split('||')[0]==v['id'].split('||')[0] or facts(t)[0]==facts(v)[0] for v in train)
        if m['no_ties']:cut.append(t)
    assert len(cut)==68
    result={}
    for key,panel in [('all',ts),('later',ts[16:]),('early',ts[:16]),('no_ties',cut)]:
        z=result[key]=summarize(data,panel)
        print(key,[z['table'][k]['means']['avg'] for k in ORDER])
    assert result['all']['tests']['at3']['paired']==read(A/'content_report01/summary.json')['live_minus']['fixed']['avg']['comparison']
    result['sha']=digest(o/'items.jsonl');write(o/'report.json',result)
    panels=[]
    for t in ts:
        i=t['i'];html=context(elements(t));tags=[]
        for k,name in zip(ORDER,NAMES):
            x=data[i,k];v=x['score']
            label='缺判' if not v else '　'.join(f"{w} {v[d]}" for w,d in zip(['历史','策略','连贯','易懂'],DIMS))
            html+=card(name,texts[i,k],label,('%.2f'%v['avg']) if v else '缺判')
        if all(data[i,k]['score'] for k in ORDER):
            for field in ['update','at2','last']:
                u,v=TESTS[field];diff=data[i,u]['score']['avg']-data[i,v]['score']['avg']
                if diff:tags.append(field+('up' if diff>0 else 'down'))
        panels.append(dict(title=f"开发 {i}　题 {facts(t)[0]}",html=html,filter=tags))
    page(o,'三轮原稿.html','同一学生，三轮导师怎么教','140 人 · 普通输入，无技能、无预填 · Content 单项四维均分。第一轮共用。筛选只改变展示，不改变分母。',panels,
       dict(updateup='动态第二轮高于第一轮',updatedown='动态第二轮低于第一轮',at2up='第二轮动态高于冻结',at2down='第二轮动态低于冻结',lastup='动态第三轮继续升分',lastdown='动态第三轮降分'))
if __name__=='__main__':report(Path(sys.argv[1]),*sys.argv[2:])
