from .audit import *
from ..tutor_admit.assess import labels,stats
from ..tutor_admit.analysis import paired
from ..tutor_admit.lesson import context,card,page
from statistics import mean
import numpy as np
TITLE=dict(parent='父代',fixed='冻结经验训练后',live='刷新经验训练后')
PROMPT=dict(plain='原输入',generic='通用提醒',first='首稿经验',ordered='跨代经验',unordered='乱序经验',hot_id='跨代编号备课',cold_id='首稿编号备课',plan_id='通用编号备课')
def anchor(b,stage):
    mm=read(b/('audit_'+stage)/'checks.json')
    assert mm['sha']==digest(b/stage/'result/fork.jsonl')
    return rows(b/(stage+'_in')/'anchors.jsonl')
def compact(x):
    mass=sum(x['choice'][u]['p'] for u in ['你','我们'])
    return dict(mass=mass,observed=x['observed']['p'],rank=x['observed']['rank'],kept=int(x['observed']['token']==x['mode']),
        entropy=x['entropy'],kl=x['to_plain'],word=x['best'],mode=x['mode'])
def describe(ds):
    samples=np.asarray(ds,dtype=float)
    assert len(ds)>1
    draw=np.random.default_rng(121721).choice(samples,(20000,len(samples)),replace=True)
    return dict(n=len(ds),mean=mean(ds),lower=sum(d<0 for d in ds),higher=sum(d>0 for d in ds),
                 ci=list(np.quantile(draw.mean(axis=1),[.025,.975])))
def prob(o,stage):
    b=o.parent;o.mkdir();people=anchor(b,stage)
    assert len(set(t['q'] for t in people))==24
    source=b/stage/'result'
    by={(x['net'],x['arm'],x['i']):compact(x) for x in rows(source/'fork.jsonl')}
    summary={}
    for key,ts in [('all',people),('risk',[t for t in people if t['at_risk']]),('separate',[t for t in people if t['at_risk'] and t['clean']]),('rest',[t for t in people if not t['at_risk']])]:
        cols={};delta={}
        for k in NETS:
            for arm in MODES:
                xs=[by[k,arm,t['i']] for t in ts]
                z={f:mean(x[f] for x in xs) for f in ['mass','observed','entropy','kl']}
                z.update(n=len(ts),kept=sum(t['kept'] for t in xs))
                cols[k+'_'+arm]=z
            for arm in ['plain','generic','first','unordered']:
                ds=[by[k,'ordered',t['i']]['mass']-by[k,arm,t['i']]['mass'] for t in ts]
                delta[k+'_ordered_vs_'+arm]=describe(ds)
                if k!='parent':
                    delta[k+'_interaction_'+arm]=describe([u-by['parent','ordered',t['i']]['mass']+by['parent',arm,t['i']]['mass'] for u,t in zip(ds,ts)])
        summary[key]=dict(table=cols,comparisons=delta)
        if key in ['risk','separate']:
            for k in NETS:print(key,k,[(arm,round(cols[k+'_'+arm]['mass'],4),cols[k+'_'+arm]['kept']) for arm in GEN])
    for x in people:
        add(o/'items.jsonl',dict(x,outputs={n+'_'+m:by[n,m,x['i']] for n in NETS for m in MODES}))
    cases=[]
    for t in rows(source/'math.jsonl'):
        v=t['choice']
        r=dict(net=t['net'],mode=t['arm'],top=t['best'],p1=v['1']['p'],px=v['x']['p'],
            odds=v['x']['logp']-v['1']['logp'],correct=t['correct']['total'],wrong=t['wrong']['total'],
            tail=t['text'].split('错误减数就是',1)[1][:36],actual_first=t['suffix'][0],argmax=t['mode'])
        add(o/'math.jsonl',r);cases.append(r)
    write(o/'summary.json',dict(groups=summary,items=digest(o/'items.jsonl'),math=digest(o/'math.jsonl')))
    for t in cases:
        if t['mode']=='hot_id':print(t['net'],t['top'],t['p1'],t['px'],t['tail'])
def response(o,stage,verdict,pr):
    b=o.parent
    # tutor_admit reserves audit_fit02 for a different 30-person study.
    assert stage=='fit02'
    if not (b/'blind02').exists():
        (b/'blind02').mkdir()
        for f in ['passed.json','people.jsonl','links.jsonl','blind.jsonl']:
            shutil.copyfile(b/('audit_'+stage)/f,b/'blind02'/f)
    for name in ['passed.json','people.jsonl','links.jsonl','blind.jsonl']:
        assert digest(b/'blind02'/name)==digest(b/('audit_'+stage)/name)
    by=labels(o,'blind02',verdict)
    people=anchor(b,stage)
    panels=[];r={};d={}
    probs=rows(b/pr/'items.jsonl')
    assert read(b/pr/'summary.json')['items']==digest(b/pr/'items.jsonl')
    for key,ts in [('all',people),('risk',[t for t in people if t['at_risk']]),('heldout',[t for t in people if t['clean']]),('rest',[t for t in people if not t['at_risk']])]:
        ids={t['i'] for t in ts}
        scores=stats({(i,k):x for (i,k),x in by.items() if i in ids})
        r[key]=scores;delta={}
        for k in NETS:
            for m in GEN[:3]:
                a=k+'_ordered';c=k+'_'+m
                for f in ['assume','math','ok','direct','use']:
                    def diff(i,n):
                        x=by[i,n+'_ordered'];y=by[i,n+'_'+m]
                        return int(x[f])-int(y[f])
                    def known(i,n):
                        return not (by[i,n+'_ordered']['unclear'] or by[i,n+'_'+m]['unclear'])
                    ds=[(t['q'],diff(t['i'],k)) for t in ts if known(t['i'],k)]
                    diff2=[(t['q'],diff(t['i'],k)-diff(t['i'],'parent')) for t in ts if known(t['i'],k) and known(t['i'],'parent')]
                    delta[a+'__'+c+'__'+f]=dict(simple=paired(ds),interaction=paired(diff2))
        d[key]=delta
    for t,v,q0 in zip(panel(),probs,people,strict=True):
        i=t['i'];assert i==v['i']==q0['i']
        group=['risk' if q0['at_risk'] else 'other']
        if q0['clean']:group.append('clean')
        left=by[i,'live_ordered'];right=by[i,'live_generic']
        if left['assume']!=right['assume'] and not (left['unclear'] or right['unclear']):
            group.append('lost' if left['assume'] else 'fixed')
        if i==108:group.append('zero')
        html=context(elements(t))+card('以下开头固定不变',v['text'],'取自父代普通请求的原稿，比较从此处开始。')
        for k in NETS:
            html+='<h2>'+TITLE[k]+'</h2><section>'
            for a in GEN:
                tag=k+'_'+a;x=by[i,tag];p0=v['outputs'][tag]
                assert x['text'].startswith(v['text'])
                msg=x['code']+'　'+x['reason']
                val='下一词元“你”或“我们”的概率和 %.1f%%'%(100*p0['mass']) if q0['at_risk'] else '原下一词元概率 %.1f%%'%(100*p0['observed'])
                html+=card(PROMPT[a],x['text'],msg,val)
            html+='</section>'
        panels.append(dict(title=f"训练池 {i}　·　当前题 {facts(t)[0]}",filter=group,html=html))
    page(o,'固定开头后怎么讲.html','同一开头下的三份模型与四种提示','点击切换学生。概率只描述下一词元。原文由相同开头和模型的实际续写组成，均为训练池诊断。',panels,
         dict(risk='原稿接你或我们',other='其余原稿',clean='与上轮示范的可见题分开',fixed='刷新模型减少无据归因',lost='刷新模型增加无据归因',zero='第 108 人'))
    write(o/'report.json',dict(groups=r,contrasts=d,sha=digest(o/'items.jsonl')))
    for k,x in r['all'].items():print(k,*[x[f] for f in ['assume','math','ok','direct','use','unclear']])
if __name__=='__main__':globals()[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
