from .compile import *
from ..tutor_admit.assess import labels,stats
from ..tutor_admit.explicit import status as explicit
from ..tutor_admit.analysis import paired,holm
from ..tutor_admit.lesson import page,card,context
from html import escape
def screen(table,name):
    v=table[name];checks={}
    for base in ('live3_plain','live3_principle'):
        w=table[base]
        checks[base]=dict(gain=v['target']>=w['target']+3,ok=v['ok']>=w['ok'],known=min(v['n']-v['unclear'],w['n']-w['unclear'])>=23,
            **{k:v[k]<=w[k] for k in ['assume','math','history','direct']})
    return dict(checks=checks,passed=all(all(y.values()) for y in checks.values()))
def report(o,stage,dk):
    ts=panel24();assert ts==rows(o.parent/stage/'people.jsonl')
    by=labels(o,stage,dk);assert len(by)==168
    table=stats(by)
    for k,v in table.items():
        v.update(target=0,explicit=0)
        for t in ts:
            x=by[t['i'],k]
            x['explicit']=explicit(t,x['text'])
            x['target']=bool(x['explicit'] and x['ok'] and x['use'])
            add(o/'full.jsonl',x)
            v['target']+=x['target'];v['explicit']+=x['explicit']
        print(k,*[v[key] for key in 'target ok use assume math history direct unclear limit'.split()])
    diffs={}
    for a in ('live3_chrono','live3_plain'):
        diffs[a]={}
        for k in table:
            if a==k:continue
            diffs[a][k]={}
            for field in ['target','ok','use','assume','history','math','direct']:
                diffs[a][k][field]=paired([(facts(t)[0],int(by[t['i'],a][field])-int(by[t['i'],k][field])) for t in ts])
            diffs[a][k]['same']=sum(by[t['i'],a]['key']==by[t['i'],k]['key'] for t in ts)
    adjusted=holm({k:diffs['live3_chrono'][k]['target']['p'] for k in ('live3_plain','live3_principle')})
    gate={k:screen(table,k) for k in ('live3_chrono','live3_shuffle','live3_last')}
    chronology=all(table['live3_chrono']['target']>table[k]['target'] for k in ('live3_last','live3_shuffle'))
    candidates=[k for k,v in gate.items() if v['passed']]
    result=dict(table=table,comparisons=diffs,holm=adjusted,gate=gate,chronology=chronology,candidates=candidates,sha=digest(o/'full.jsonl'))
    write(o/'summary.json',result);print('candidate',candidates,'chronology',chronology,'p',adjusted)
def viewer(o,src):
    o.mkdir();b=o.parent;ts=panel24()
    assert read(b/src/'summary.json')['sha']==digest(b/src/'full.jsonl')
    by={(x['i'],x['name']):x for x in rows(b/src/'full.jsonl')}
    names={'live3_plain':'普通输入','live3_principle':'通用原则','live3_last':'末稿动作','live3_shuffle':'乱序动作','live3_chrono':'正序动作','live1_plain':'第一轮','live2_plain':'第二轮'}
    cards=cards2(b);panels=[]
    for t in ts:
        i=t['i'];tags=[];html=context(elements(t))
        for k in ('live3_chrono','live3_principle','live3_last','live3_shuffle','live3_plain','live2_plain','live1_plain'):
            x=by[i,k];key=k.split('_')[-1]
            if key in cards:html+='<details><summary>查看'+names[k]+'</summary>'+card('适用与边界',cards[key]['content']['when'],cards[key]['content']['avoid'])+card('动作',cards[key]['content']['move'],'')+'</details>'
            label='通过' if x['target'] else '缺判' if x['unclear'] else '整稿合格' if x['ok'] else '未过'
            html+=card(names[k],x['text'],x['reason'],label+' · '+x['code'])
        for k,tag in [('live3_plain','plain'),('live3_principle','general')]:
            diff=by[i,'live3_chrono']['target']-by[i,k]['target']
            if diff:tags.append(tag+('up' if diff>0 else 'down'))
        panels.append(dict(title=f"训练序号 {i}　题 {facts(t)[0]}",html=html,filter=tags))
    page(o,'三代技能验证.html','中途学到的动作能迁移吗','24 人 · 每人七份原稿 · 通过要求整稿合格、具体联系、同句题号正误可查。筛选比较正序动作与末轮原始或通用原则。',panels,
        dict(plainup='相对普通新增',plaindown='相对普通失去',generalup='相对通用新增',generaldown='相对通用失去'))
if __name__=='__main__':{'report':report,'viewer':viewer}[sys.argv[2]](Path(sys.argv[1]),*sys.argv[3:])
