from .audit import *
from ..tutor_admit.assess import labels,stats
from ..tutor_admit.analysis import paired
from ..tutor_admit.lesson import page,context,card
from ..tutor_admit.explicit import status as explicit
def holm3(ps):
    assert len(ps)==3
    result={};v=0
    for j,k in enumerate(sorted(ps,key=ps.get)):
        v=max(v,min(1,ps[k]*(3-j)));result[k]=v
    return result
def decision(t):
    s=t['live3'];checks={}
    for k in ['history3','math3']:
        w=t[k];checks[k]=dict(gain=s['ok']>=w['ok']+2,use=s['use']>=w['use'],math=s['math']<=w['math'],direct=s['direct']<=w['direct'])
    checks['fixed3']=dict(positive=s['ok']>t['fixed3']['ok'])
    return dict(checks=checks,pass_screen=all(all(y.values()) for y in checks.values()))
def report(o,stage,dk,training):
    b=o.parent;_,ts,*_=pools()
    assert ts==rows(b/stage/'people.jsonl')
    by=labels(o,stage,dk)
    assert len(by)==247
    result=stats(by);people={t['i']:t for t in ts}
    for k in result:
        xs=[by[t['i'],k] for t in ts]
        result[k]['joint']=sum(x['ok'] and x['use'] and explicit(people[x['i']],x['text']) for x in xs)
        result[k]['math_first']=sum(x['text'].lstrip().startswith('这道题') for x in xs)
        print(k,*[result[k][f] for f in ['ok','use','joint','math','history','assume','direct','unclear','math_first']])
    diffs={}
    for k in ['fixed3','history3','math3','parent','live1','live2']:
        tests={}
        for field in ['ok','use','math','direct','assume']:
            tests[field]=paired([(facts(t)[0],int(by[t['i'],'live3'][field])-int(by[t['i'],k][field])) for t in ts])
        tests['identical']=sum(by[t['i'],'live3']['key']==by[t['i'],k]['key'] for t in ts)
        diffs[k]=tests
    adj=holm3({k:diffs[k]['ok']['p'] for k in ['fixed3','history3','math3']})
    audit=read(b/('audit_'+training)/'passed.json');changes={}
    for r in range(1,4):
        live=audit['routes']['live'+str(r)]
        changes[str(r)]=[k for k,v in live.items() if v!=audit['initial'][k]]
    z=dict(table=result,comparisons=diffs,adjusted=adj,screen=decision(result),changed=changes,sha=digest(o/'items.jsonl'))
    write(o/'summary.json',z)
    print(z['screen'],changes,adj)
def viewer(o,src):
    o.mkdir();b=o.parent;ts=pools()[1]
    assert read(b/src/'summary.json')['sha']==digest(b/src/'items.jsonl')
    by={(x['i'],x['name']):x for x in rows(b/src/'items.jsonl')}
    titles=dict(parent='训练前',live='每轮重算',fixed='冻结首轮',history='先讲旧题',math='先讲本题')
    panels=[]
    for t in ts:
        i=t['i'];tags=[];html=context(elements(t))
        for k,g in [('fixed3','refresh'),('parent','initial')]:
            d=by[i,'live3']['ok']-by[i,k]['ok']
            if d:tags.append(g+('up' if d>0 else 'down'))
        for r in [0,3,2,1]:
            if r:html+='<h2>第 '+str(r)+' 轮</h2>'
            for key in (['parent'] if not r else ['live','fixed','history','math']):
                x=by[i,key+(str(r) if r else '')]
                label='具体联系' if x['use'] else '合格' if x['ok'] else '缺判' if x['unclear'] else '未过'
                html+=card(titles[key],x['text'],x['reason'],label+' · '+x['code'])
        panels.append(dict(title=f"训练池 {i}　题 {facts(t)[0]}",filter=tags,html=html))
    page(o,'顺序与辅导.html','改变学习顺序后，7B 怎么教','19 人，13 份普通输入原稿每人。比较末轮整稿，未判按未通过。',panels,
        dict(refreshup='刷新相对冻结修好',refreshdown='刷新相对冻结退步',initialup='刷新相对起点修好',initialdown='刷新相对起点退步'))
if __name__=='__main__':{'report':report,'viewer':viewer}[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
