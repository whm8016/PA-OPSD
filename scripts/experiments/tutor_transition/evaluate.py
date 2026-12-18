from .pack import *
from ..tutor_admit.assess import labels,stats
from ..tutor_admit.explicit import status
from ..tutor_admit.analysis import paired,holm
from ..tutor_admit.lesson import context,page,card
NAMES=dict(plain='无技能',generic='通用提醒',first='首稿技能',unordered='乱序技能',ordered='跨代技能',plan='通用备课',cold='首稿技能备课',hot='跨代技能备课')
NAMES.update(plan_id='编号通用备课',cold_id='编号首稿备课',hot_id='编号跨代备课')
def decision(r):
    x=r['hot'];tests={}
    for k in ['plan','cold','plain']:
        y=r[k]
        tests[k]=dict(net=x['target']-y['target']>=3,all=x['ok']>=y['ok'],answers=max(x['unclear'],y['unclear'])<=2,
                     **{f:x[f]<=y[f] for f in ['history','math','assume','direct']})
    return dict(checks=tests,pass_gate=all(all(a.values()) for a in tests.values()))
def report(o,stage,dk):
    b=o.parent
    by=labels(o,stage,dk);r=stats(by);ts=panel(); assert ts==rows(b/stage/'people.jsonl')
    panels=[]
    for t in ts:
        i=t['i'];c=context(elements(t))+'<section>';kinds=[]
        for k in ARMS:
            x=by[i,k];x['exact']=status(t,x['text'])
            x['target']=bool(x['use'] and x['exact'] and x['ok'])
            add(o/'paired.jsonl',x)
            c+=card(NAMES[k],x['text'] or '（空稿）',x['code']+'　'+x['reason'],'合格且有具体联系' if x['target'] else '未满足主判据')
        for k in ['cold','plan','plain']:
            d=int(by[i,'hot']['target'])-int(by[i,k]['target'])
            if d:kinds.append(k+('win' if d>0 else 'loss'))
        panels.append(dict(title=f'训练池 {i}　·　当前题 {facts(t)[0]}',filter=kinds,html=c+'</section>'))
    for k in ARMS:
        for f in ['exact','target']:
            r[k][f]=sum(int(by[t['i'],k][f]) for t in ts)
        assert r[k]['n']==24
        print(k,*[r[k][v] for v in ['target','ok','use','exact','history','assume','math','direct','unclear']])
    delta={}
    for k in ARMS:
        if k=='hot':continue
        d={}
        for f in ['target','ok','history','assume','math','direct']:
            vals=[(facts(t)[0],int(by[t['i'],'hot'][f])-int(by[t['i'],k][f])) for t in ts]
            d[f]=paired(vals)
        delta[k]=d
    tests=holm({k:delta[k]['target']['p'] for k in ['cold','plan']})
    gate=decision(r)
    write(o/'summary.json',dict(table=r,diff=delta,holm=tests,gate=gate,sha=digest(o/'paired.jsonl')))
    ix={k:r[k+'_id'] for k in ['plan','cold','hot']};ix['plain']=r['plain']
    other={}
    for g in ['plan','cold','hot']:
        for left,right in [(g+'_id',g),('hot_id',g+'_id')]:
            if left==right:continue
            other[left+'__'+right]={f:paired([(facts(t)[0],int(by[t['i'],left][f])-int(by[t['i'],right][f])) for t in ts]) for f in ['target','ok']}
    write(o/'supplement.json',dict(gate=decision(ix),deltas=other))
    print(gate,tests)
    page(o,'技能验证.html','同一名导师，换一种备课方式','固定训练池中留出的 24 人。各格是独立生成的原稿。主指标同时要求整体合格、具体数学联系和旧题号与正误同句可查。',panels,
         {k+z:('跨代备课胜过' if z=='win' else '跨代备课落后于')+NAMES[k] for k in ['cold','plan','plain'] for z in ['win','loss']})
if __name__=='__main__':report(Path(sys.argv[1]),*sys.argv[2:])
